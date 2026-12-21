#!/usr/bin/env python3
"""Encode Qwen2.5-7B-Instruct (4 shards) & SmolLM2-1.7B-Instruct (1 shard) into PLW\\x01 shards.

100% offline (HF_HUB_OFFLINE=1, 0 bytes downloaded). Outputs gitignored under `target/lw-plw/`.
Verifies exact SHA-256 full restore, ARM64 CRC32C verify speed, Rust streaming peak RSS,
and fresh-process OS `phys_footprint` via `plw_loader.load_plw_rex_model(shard_dir)`.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

REPO = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-review")
PLW_CLI = REPO / "target/lw-rust/release/plw-cli"
MODELS_ROOT = REPO / "target/lw-models"
PLW_ROOT = REPO / "target/lw-plw"
OUT_JSON = REPO / "lab/living_weights/rust_stream/dev_large_plw_results.json"

SPECS = [
    ("smollm2_17b", MODELS_ROOT / "SmolLM2-1.7B-Instruct"),
    ("qwen25_7b", MODELS_ROOT / "Qwen2.5-7B-Instruct"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def run_json(cmd: list[str]) -> dict:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"cmd failed ({p.returncode}): {cmd}\nstderr: {p.stderr}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def probe_loader_footprint(plw_dir: Path, label_tag: str) -> dict:
    code = f"""
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, "{REPO}/lab/living_weights/rust_stream")
import mlx.core as mx
from plw_loader import load_plw_rex_model
t0 = time.perf_counter()
w, st = load_plw_rex_model("{plw_dir}", verify_crc=True)
mx.synchronize()
load_s = time.perf_counter() - t0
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
vp = subprocess.run(["vmmap", "-wide", str(os.getpid())], capture_output=True, text=True)
open_mmaps = sum(1 for ln in vp.stdout.splitlines() if ("{label_tag}" in ln.lower() or "lw-plw" in ln.lower() or "lw-models" in ln.lower()) and (".safetensors" in ln or ".plw" in ln))
print(json.dumps({{
    "load_secs_incl_crc": round(load_s, 4),
    "shard_count": st["shard_count"],
    "rex_matrices": st["rex_matrices"],
    "raw_tensors": st["raw_tensors"],
    "phys_footprint_mb": round(int(proc.get("footprint", 0)) / 1e6, 2),
    "malloc_dirty_mb": round(malloc_d / 1e6, 2),
    "graphics_dirty_mb": round(gfx_d / 1e6, 2),
    "mx_active_mb": round(mx.get_active_memory() / 1e6, 2),
    "mx_peak_mb": round(mx.get_peak_memory() / 1e6, 2),
    "open_weight_mmaps": open_mmaps,
}}))
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"loader probe failed for {plw_dir}:\n{p.stderr}\n{p.stdout}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def main() -> None:
    assert PLW_CLI.exists()
    PLW_ROOT.mkdir(parents=True, exist_ok=True)
    report = {"loadavg_before": list(os.getloadavg()), "models": {}}

    for name, src_dir in SPECS:
        shards = sorted(src_dir.glob("*.safetensors"))
        assert shards, f"no safetensors in {src_dir}"
        total_orig = sum(s.stat().st_size for s in shards)
        print(f"=== {name}: {len(shards)} shard(s), {total_orig/1e9:.3f} GB ===", flush=True)
        model_entry = {
            "src_dir": str(src_dir),
            "shard_count": len(shards),
            "orig_bytes": total_orig,
            "orig_sha256": {},
            "profiles": {},
        }
        # Compute source SHA-256 once per shard for exact restore checks.
        for sh in shards:
            model_entry["orig_sha256"][sh.name] = sha256_file(sh)

        # Keep `rex4` and `rex3` directories on disk for @metal-kern & @verifier; measure `dense` and delete temp.
        for prof in ("rex4", "rex3", "dense"):
            keep = prof in ("rex4", "rex3")
            out_dir = (PLW_ROOT / f"{name}_{prof}") if keep else Path(tempfile.mkdtemp(prefix=f"plw_{name}_dense_"))
            out_dir.mkdir(parents=True, exist_ok=True)
            shard_rows = []
            tot_arch = 0
            tot_enc_s = 0.0
            max_enc_rss = 0.0
            tot_ver_s = 0.0
            max_ver_rss = 0.0
            tot_rest_s = 0.0
            max_rest_rss = 0.0
            codec_counts = [0] * 10
            codec_stored = [0] * 10

            for sh in shards:
                plw_path = out_dir / (sh.stem + ".plw")
                enc = run_json([str(PLW_CLI), "encode", str(sh), str(plw_path), prof])
                ver = run_json([str(PLW_CLI), "verify", str(plw_path)])
                # Full exact byte-for-byte restore + SHA-256 verification on every shard!
                with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as tf:
                    rest_path = Path(tf.name)
                try:
                    dec = run_json([str(PLW_CLI), "restore", str(plw_path), str(rest_path)])
                    r_sha = sha256_file(rest_path)
                    assert r_sha == model_entry["orig_sha256"][sh.name], f"SHA-256 mismatch on {sh.name}/{prof}!"
                finally:
                    rest_path.unlink(missing_ok=True)

                tot_arch += enc["archive_bytes"]
                tot_enc_s += enc["secs"]
                max_enc_rss = max(max_enc_rss, enc["peak_rss_mib"])
                tot_ver_s += ver["secs"]
                max_ver_rss = max(max_ver_rss, ver["peak_rss_mib"])
                tot_rest_s += dec["secs"]
                max_rest_rss = max(max_rest_rss, dec["peak_rss_mib"])
                for i in range(10):
                    codec_counts[i] += enc["codec_counts"][i]
                    codec_stored[i] += enc["codec_stored"][i]
                shard_rows.append({
                    "shard": sh.name,
                    "orig_bytes": enc["orig_bytes"],
                    "archive_bytes": enc["archive_bytes"],
                    "bpw": enc["bpw_bf16_equiv"],
                    "enc_secs": enc["secs"],
                    "enc_rss_mib": enc["peak_rss_mib"],
                    "verify_secs": ver["secs"],
                    "restore_secs": dec["secs"],
                    "restore_rss_mib": dec["peak_rss_mib"],
                    "sha256_exact": True,
                })
                if not keep:
                    plw_path.unlink()

            if not keep:
                out_dir.rmdir()

            prof_entry = {
                "kept_dir": str(out_dir) if keep else None,
                "archive_bytes": tot_arch,
                "ratio": round(tot_arch / total_orig, 6),
                "bpw_bf16_equiv": round((tot_arch / total_orig) * 16.0, 4),
                "mem_saved_pct": round((1.0 - tot_arch / total_orig) * 100.0, 3),
                "enc_secs": round(tot_enc_s, 3),
                "enc_mb_s": round((total_orig / 1e6) / tot_enc_s, 1),
                "enc_max_rss_mib": max_enc_rss,
                "verify_secs": round(tot_ver_s, 4),
                "verify_mb_s": round((tot_arch / 1e6) / tot_ver_s, 1),
                "verify_max_rss_mib": max_ver_rss,
                "restore_secs": round(tot_rest_s, 3),
                "restore_mb_s": round((total_orig / 1e6) / tot_rest_s, 1),
                "restore_max_rss_mib": max_rest_rss,
                "codec_counts": codec_counts,
                "codec_stored": codec_stored,
                "all_shards_sha256_exact": True,
                "shards": shard_rows,
            }
            if keep:
                prof_entry["fresh_loader_footprint"] = probe_loader_footprint(out_dir, name)
                fp = prof_entry["fresh_loader_footprint"]
                print(
                    f"  {prof:5s}: {tot_arch/1e9:6.3f} GB ({prof_entry['bpw_bf16_equiv']:.3f} b/w, -{prof_entry['mem_saved_pct']:.2f}%)  "
                    f"enc={prof_entry['enc_mb_s']:.0f} MB/s (rss={max_enc_rss:.1f} MiB)  "
                    f"ver={prof_entry['verify_mb_s']:.0f} MB/s  rest={prof_entry['restore_mb_s']:.0f} MB/s  "
                    f"OS_fp={fp['phys_footprint_mb']:.1f} MB (malloc={fp['malloc_dirty_mb']:.1f}, gfx={fp['graphics_dirty_mb']:.1f}, mmaps={fp['open_weight_mmaps']})",
                    flush=True,
                )
            else:
                print(
                    f"  {prof:5s}: {tot_arch/1e9:6.3f} GB ({prof_entry['bpw_bf16_equiv']:.3f} b/w, -{prof_entry['mem_saved_pct']:.2f}%)  "
                    f"enc={prof_entry['enc_mb_s']:.0f} MB/s (rss={max_enc_rss:.1f} MiB)  "
                    f"ver={prof_entry['verify_mb_s']:.0f} MB/s  rest={prof_entry['restore_mb_s']:.0f} MB/s  [temp deleted]",
                    flush=True,
                )
            model_entry["profiles"][prof] = prof_entry

        report["models"][name] = model_entry

    report["loadavg_after"] = list(os.getloadavg())
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"DONE! Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
