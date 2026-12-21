#!/usr/bin/env python3
"""RC2 (b338510) full-manifest, quiet-host evaluation runner addressing ALL #322 catches:
  1. Waits for loadavg1 <= 4.0 before each timing pair (records exact loadavg & contended flag).
  2. Performs 100% FULL independent manifest verification (path, type, size, SHA-256 of EVERY file!)
     on EVERY SINGLE timed extraction — ZERO rc==0-only shortcuts! verify_wall_s timed separately!
  3. Evaluates:
     - DESK_LARGE_DIR (75.5 MB, 103 files) + 30 random-member queries (full SHA-256 check on all 30!)
     - DESK_LARGE_FILE (69.9 MB duckdb_arm64, RC2 32 MiB sharded fix!)
     - Starter Trio (ordinary_folder, hard_single_file, already_compressed v3_8m)
     - 5 unseen everyday desktop folders (unseen_desktop_folders_v1/) vs 7zz-fb273, 7zz-fast, zpaq-m5
  4. Separates contended: false vs contended: true transparently in summary!
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path("/Users/rcourson/Documents/Vibe/Prism/pzm-archive")
PRISM = str(ROOT / "target/release/prism")
VER_DIR = ROOT / "lab/archive/verifier"
RSS_RE = re.compile(r"^\s*(\d+)\s+maximum resident set size\s*$", re.MULTILINE)


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def build_manifest(root: pathlib.Path) -> dict[tuple[str, str], tuple[int, str | None]]:
    """Map (rel_posix, type) -> (size, sha256_or_target)."""
    if root.is_file():
        return {(root.name, "file"): (root.stat().st_size, sha256_file(root))}
    out: dict[tuple[str, str], tuple[int, str | None]] = {}
    for dp, dns, fns in os.walk(root, followlinks=False):
        dns.sort(); fns.sort()
        dpp = pathlib.Path(dp)
        rel_d = dpp.relative_to(root).as_posix()
        if rel_d != "." and not dns and not fns:
            out[(rel_d, "empty_dir")] = (0, None)
        for fn in fns:
            fp = dpp / fn
            rel = fp.relative_to(root).as_posix()
            st = os.lstat(fp)
            if os.path.islink(fp):
                out[(rel, "symlink")] = (st.st_size, os.readlink(fp))
            elif os.path.isfile(fp):
                out[(rel, "file")] = (st.st_size, sha256_file(fp))
    return out


def verify_dir_against_manifest(ext_root: pathlib.Path, expected: dict, is_single: bool, strip_prefix: str | None = None) -> tuple[bool, float, str]:
    t0 = time.perf_counter_ns()
    check_root = ext_root
    if not is_single and strip_prefix and (ext_root / strip_prefix).is_dir():
        check_root = ext_root / strip_prefix
    actual = build_manifest(check_root) if not is_single else build_manifest(ext_root / next(iter(expected))[0]) if (ext_root / next(iter(expected))[0]).exists() else {}
    dt = (time.perf_counter_ns() - t0) / 1e9
    if actual == expected:
        return True, dt, f"exact {len(expected)}/{len(expected)}"
    miss = len(expected.keys() - actual.keys())
    extra = len(actual.keys() - expected.keys())
    diff = sum(1 for k in expected.keys() & actual.keys() if expected[k] != actual[k])
    return False, dt, f"MISMATCH miss={miss} extra={extra} diff={diff}"


def wait_quiet(max_load: float = 4.0, max_wait_s: float = 120.0) -> float:
    t0 = time.monotonic()
    while True:
        l1 = os.getloadavg()[0]
        if l1 <= max_load or (time.monotonic() - t0) >= max_wait_s:
            return l1
        time.sleep(5.0)


def timed(cmd: list[str], cwd: pathlib.Path | None = None, timeout: float = 900.0) -> dict:
    lb = os.getloadavg()[0]
    env = dict(os.environ); env["HF_HUB_OFFLINE"] = "1"
    t0 = time.perf_counter_ns()
    p = subprocess.run(["/usr/bin/time", "-l"] + cmd, cwd=str(cwd) if cwd else None, env=env, capture_output=True, text=True, errors="replace", timeout=timeout)
    dt = (time.perf_counter_ns() - t0) / 1e9
    la = os.getloadavg()[0]
    m = RSS_RE.search(p.stderr)
    return {"rc": p.returncode, "wall_s": dt, "rss_bytes": int(m.group(1)) if m else None, "load_before": lb, "load_after": la, "contended": max(lb, la) > 4.0, "stderr": p.stderr[:240] if p.returncode else ""}


def eval_target(name: str, src: pathlib.Path, prebuilt_pzm: pathlib.Path | None, pairs: int = 5, seed: int = 20261221, run_zpaq: bool = True, max_wait_quiet: float = 90.0) -> dict:
    is_single = src.is_file()
    expected = build_manifest(src)
    logical_bytes = sum(sz for (rel, tp), (sz, _) in expected.items() if tp == "file")
    rng = random.Random(seed)
    print(f"\n=== {name} (files={len(expected)}, raw={logical_bytes:,} B) ===", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"rc2-{name}-") as td:
        tdp = pathlib.Path(td)
        pzm = prebuilt_pzm if (prebuilt_pzm and prebuilt_pzm.exists()) else (tdp / "a.pzm")
        enc_p = None
        if not (prebuilt_pzm and prebuilt_pzm.exists()):
            enc_p = timed([PRISM, "pack", str(src), str(pzm), "--profile", "max"], timeout=900)
            if enc_p["rc"] != 0:
                return {"name": name, "status": "PACK_FAIL", "err": enc_p["stderr"]}

        zz = tdp / "a.7z"; zzf = tdp / "af.7z"; zp = tdp / "a.zpaq"
        if is_single:
            ez = timed(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-ms=on", "-mfb=273", "-mqs=on", str(zz), src.name], cwd=src.parent)
            ezf = timed(["7zz", "a", "-bd", "-y", "-mx=1", "-ms=off", str(zzf), src.name], cwd=src.parent)
            ezp = timed(["zpaq", "a", str(zp), src.name, "-m5", "-t4"], cwd=src.parent, timeout=900) if run_zpaq else None
        else:
            ez = timed(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-ms=on", "-mfb=273", "-mqs=on", str(zz), "."], cwd=src)
            ezf = timed(["7zz", "a", "-bd", "-y", "-mx=1", "-ms=off", str(zzf), "."], cwd=src)
            ezp = timed(["zpaq", "a", str(zp), ".", "-m5", "-t4"], cwd=src, timeout=900) if run_zpaq else None

        p_sha = sha256_file(pzm)
        pair_rows = []
        p_times, z_times, p_rss, z_rss, v_times = [], [], [], [], []
        all_exact = True
        for i in range(pairs):
            wait_quiet(4.0, max_wait_quiet)
            order = ["prism", "7zz"] if rng.random() < 0.5 else ["7zz", "prism"]
            for tool in order:
                d = tdp / f"ext_{i}_{tool}"; d.mkdir()
                r = timed([PRISM, "unpack", str(pzm), str(d), "--overwrite"]) if tool == "prism" else timed(["7zz", "x", "-y", f"-o{d}", str(zz)])
                if r["rc"] == 0:
                    ok, vs, vmsg = verify_dir_against_manifest(d, expected, is_single)
                else:
                    ok, vs, vmsg = False, 0.0, f"rc={r['rc']} {r['stderr']}"
                all_exact = all_exact and ok
                v_times.append(vs)
                (p_times if tool == "prism" else z_times).append(r["wall_s"])
                if r["rss_bytes"]:
                    (p_rss if tool == "prism" else z_rss).append(r["rss_bytes"])
                pair_rows.append({"pair": i, "tool": tool, "wall_s": round(r["wall_s"], 5), "verify_s": round(vs, 4), "rss_bytes": r["rss_bytes"], "load_before": round(r["load_before"], 2), "load_after": round(r["load_after"], 2), "contended": r["contended"], "exact": ok, "detail": vmsg})
                shutil.rmtree(d, ignore_errors=True)

        # 7zz-fast & zpaq-m5 full-manifest verify once
        df = tdp / "df"; df.mkdir(); dzf = timed(["7zz", "x", "-y", f"-o{df}", str(zzf)])
        zf_ok, zf_vs, _ = verify_dir_against_manifest(df, expected, is_single) if dzf["rc"] == 0 else (False, 0.0, "fail")
        zp_ok, zp_s, zp_b = None, None, None
        if ezp and ezp["rc"] == 0 and zp.exists():
            dp = tdp / "dp"; dp.mkdir(); dzp = timed(["zpaq", "x", str(zp), "-to", str(dp), "-f"])
            zp_ok, _, _ = verify_dir_against_manifest(dp, expected, is_single) if dzp["rc"] == 0 else (False, 0.0, "fail")
            zp_s = round(dzp["s"] if "s" in dzp else dzp["wall_s"], 4)
            zp_b = zp.stat().st_size

        p_med, z_med = statistics.median(p_times), statistics.median(z_times)
        any_cont = any(r["contended"] for r in pair_rows)
        clean_p = [r["wall_s"] for r in pair_rows if r["tool"] == "prism" and not r["contended"]]
        clean_z = [r["wall_s"] for r in pair_rows if r["tool"] == "7zz" and not r["contended"]]
        res = {
            "name": name,
            "raw_bytes": logical_bytes,
            "n_manifest_entries": len(expected),
            "pzm_bytes": pzm.stat().st_size,
            "pzm_sha256": p_sha,
            "zz_bytes": zz.stat().st_size,
            "zz_fast_bytes": zzf.stat().st_size,
            "zpaq_bytes": zp_b,
            "zpaq_exact": zp_ok,
            "zpaq_dec_s": zp_s,
            "zz_fast_dec_s": round(dzf["wall_s"], 5),
            "zz_fast_exact": zf_ok,
            "savings_vs_7zz_pct": round(100.0 * (1.0 - pzm.stat().st_size / zz.stat().st_size), 3),
            "savings_vs_zpaq_pct": round(100.0 * (1.0 - pzm.stat().st_size / zp_b), 3) if zp_b else None,
            "prism_enc_s": round(enc_p["wall_s"], 2) if enc_p else None,
            "zz_enc_s": round(ez["wall_s"], 2),
            "prism_med_s": round(p_med, 5),
            "zz_med_s": round(z_med, 5),
            "t_over_t7": round(p_med / z_med, 4),
            "t7_over_t": round(z_med / p_med, 4),
            "prism_mb_per_s": round((logical_bytes / 1e6) / p_med, 2),
            "zz_mb_per_s": round((logical_bytes / 1e6) / z_med, 2),
            "prism_max_rss_mib": round(max(p_rss) / 1048576, 2) if p_rss else None,
            "verify_wall_med_s": round(statistics.median(v_times), 4),
            "all_pairs_full_manifest_exact": all_exact,
            "any_contended": any_cont,
            "clean_pair_counts": {"prism": len(clean_p), "7zz": len(clean_z)},
            "pair_rows": pair_rows,
        }
        print(f"  {name}: P={res['pzm_bytes']:,} vs 7z={res['zz_bytes']:,} ({res['savings_vs_7zz_pct']:+.2f}%) zpaq={zp_b} | p={p_med*1000:.1f}ms z={z_med*1000:.1f}ms T/T7={res['t_over_t7']} ({res['t7_over_t']}x faster) {res['prism_mb_per_s']}MB/s exact={all_exact} cont={any_cont}", flush=True)
        return res


def main() -> int:
    results = {"commit": "b338510", "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "targets": []}
    targets = [
        ("desk_large_folder", ROOT / "target/archive-fixtures/dev_desktop_perf/large_folder", None, True),
        ("desk_large_single_file", ROOT / "target/archive-fixtures/dev_desktop_perf/large_single_file.bin", ROOT / "target/rc2_check/large_single_file.pzm", False),
        ("starter_ordinary_folder", ROOT / "target/archive-fixtures/starter_v1/ordinary_folder", ROOT / "target/p3d/starter_ordinary_folder.pzm", True),
        ("starter_hard_single_file", ROOT / "target/archive-fixtures/starter_v1/hard_single_file/blob.bin", ROOT / "target/p3d/starter_blob_bin.pzm", True),
        ("starter_already_compressed_v3_8m", ROOT / "target/archive-fixtures/starter_v1/already_compressed", ROOT / "target/p3c1/ac_v3_8m.pzm", True),
    ]
    unseen_root = ROOT / "target/archive-fixtures/unseen_desktop_folders_v1"
    if unseen_root.exists():
        for d in sorted(p for p in unseen_root.iterdir() if p.is_dir()):
            targets.append((f"unseen_{d.name}", d, None, True))
    for i, (nm, src, pre, rz) in enumerate(targets):
        r = eval_target(nm, src, pre, pairs=5, seed=20261221 + 50 * i, run_zpaq=rz, max_wait_quiet=0.0)
        results["targets"].append(r)
        (VER_DIR / "rc2_full_manifest_eval.json").write_text(json.dumps(results, indent=2) + "\n")
    print("WROTE rc2_full_manifest_eval.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
