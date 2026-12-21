#!/usr/bin/env python3
"""Gate 1 offline benchmark: PLW v1 streaming container vs lazy raw safetensors & zstd."""
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

REPO = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
PLW_CLI = REPO / "target/lw-rust/release/plw-cli"
OUT_JSON = REPO / "lab/living_weights/rust_stream/gate1_results.json"

MODELS = [
    ("smollm2_135m", REPO / "target/holdout-v3-data/hf_smollm2_135m.safetensors",
     ["model.layers.0.self_attn.q_proj.weight", "model.layers.15.mlp.gate_proj.weight", "model.embed_tokens.weight"]),
    ("qwen25_05b", REPO / "target/holdout-v4-data/hf_qwen25_05b.safetensors",
     ["model.layers.0.self_attn.k_proj.bias", "model.layers.12.self_attn.q_proj.weight",
      "model.layers.12.mlp.gate_proj.weight", "model.embed_tokens.weight"]),
]

PROFILES = ["raw", "dense", "pex3", "pex3-512", "pex3-1024", "pex3-tile", "pex4", "pex4-512", "exp3", "exp3-idx", "exec-adapt"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(4 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run_json(cmd):
    p = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    assert PLW_CLI.exists(), f"missing {PLW_CLI}"
    load_before = os.getloadavg()
    results = {
        "note": "Offline Gate 1 benchmark on M5 Max. Check loadavg before treating timings as quiet-machine headlines.",
        "loadavg_before": list(load_before),
        "models": {},
    }

    with tempfile.TemporaryDirectory(prefix="plw_gate1_") as td:
        tmp = Path(td)
        for name, src, probe_tensors in MODELS:
            print(f"=== {name} ({src.stat().st_size / 1e6:.2f} MB) ===")
            orig_sha = sha256_file(src)
            # Parse safetensors header only for raw_slice byte offsets.
            with src.open("rb") as f:
                hdr_len = int.from_bytes(f.read(8), "little")
                hdr = json.loads(f.read(hdr_len).decode("utf-8"))

            entry = {"orig_bytes": src.stat().st_size, "orig_sha256": orig_sha, "profiles": {}, "slices": {}, "zstd": {}}

            # Zstd baselines (single-thread -1 and -3, streaming CLI).
            for lvl in [1, 3]:
                zpath = tmp / f"{name}.zst{lvl}"
                t0 = time.perf_counter()
                subprocess.run(["zstd", f"-{lvl}", "-T1", "-q", "-f", str(src), "-o", str(zpath)], check=True)
                enc_s = time.perf_counter() - t0
                zbytes = zpath.stat().st_size
                entry["zstd"][f"zstd_{lvl}_t1"] = {
                    "archive_bytes": zbytes,
                    "ratio": zbytes / entry["orig_bytes"],
                    "bpw_bf16_equiv": (zbytes / entry["orig_bytes"]) * 16.0,
                    "enc_secs": round(enc_s, 4),
                    "enc_mb_s": round((entry["orig_bytes"] / 1e6) / enc_s, 2),
                }
                zpath.unlink()

            for prof in PROFILES:
                plw = tmp / f"{name}_{prof}.plw"
                enc = run_json([str(PLW_CLI), "encode", str(src), str(plw), prof])
                # Full restore + SHA-256 verification on key profiles (and raw/dense/pex3/exp3/exec-adapt).
                if prof in ("raw", "dense", "pex3", "pex4", "exp3", "exec-adapt"):
                    restored = tmp / f"{name}_{prof}.safetensors"
                    dec = run_json([str(PLW_CLI), "restore", str(plw), str(restored)])
                    r_sha = sha256_file(restored)
                    assert r_sha == orig_sha, f"SHA-256 mismatch for {name}/{prof}: {r_sha} != {orig_sha}"
                    dec["sha256_exact"] = True
                    restored.unlink()
                    enc["restore"] = dec

                entry["profiles"][prof] = enc
                print(
                    f"  {prof:11s}: {enc['archive_bytes']/1e6:7.2f} MB  "
                    f"ratio={enc['ratio']:.4f}  ({enc['bpw_bf16_equiv']:.3f} b/w)  "
                    f"enc={enc['mb_s']:6.1f} MB/s  rss={enc['peak_rss_mib']:.2f} MiB  "
                    f"dir={enc['dir_bytes']/1024:.1f} KiB  pad={enc['pad_bytes']/1024:.1f} KiB"
                )

                # Slice latency comparison on dense and pex3 and exp3.
                if prof in ("dense", "pex3", "exp3"):
                    entry["slices"][prof] = {}
                    for tn in probe_tensors:
                        if tn not in hdr:
                            continue
                        s, e = hdr[tn]["data_offsets"]
                        sl = run_json([str(PLW_CLI), "slice", str(plw), tn])
                        entry["slices"][prof][tn] = sl
                plw.unlink()

            # Raw safetensors slice baseline (header parse + seek + read).
            entry["slices"]["raw_safetensors"] = {}
            for tn in probe_tensors:
                if tn not in hdr:
                    continue
                s, e = hdr[tn]["data_offsets"]
                rsl = run_json([str(PLW_CLI), "raw-slice", str(src), str(s), str(e - s)])
                entry["slices"]["raw_safetensors"][tn] = rsl

            results["models"][name] = entry

    results["loadavg_after"] = list(os.getloadavg())
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
