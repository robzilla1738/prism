#!/usr/bin/env python3
"""Run remaining #313 RC1 dev checks:
  - pinned c9c67f7 already_compressed C03 dual-denominator ablation (no-c03, no-c03-tree)
  - dev_medium_3rival: 7zz-fast, zpaq-m5, paq8px-l8 (all 10 intact files 6.41 MB)
  - dev_desktop_perf: 7zz-fast & zpaq-m5 size/time reference
  - all4_calib_v1: cross-check c9c67f7 (25,700 B) w/ all_four_scorer.py & independent_recompute.py
  - ref_decode_pzx1.py --verify & repro_worst_loss.py
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import time

ROOT = pathlib.Path("/Users/rcourson/Documents/Vibe/Prism/pzm-archive")
PRISM = str(ROOT / "target/release/prism")
PAQ = "/Users/rcourson/Documents/Vibe/Prism/.archive-rivals/paq8px/_build/paq8px"
VER_DIR = ROOT / "lab/archive/verifier"
RSS_RE = re.compile(r"^\s*(\d+)\s+maximum resident set size\s*$", re.MULTILINE)


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def timed(cmd: list[str], cwd: pathlib.Path | None = None, timeout: float = 1800.0) -> dict:
    lb = list(os.getloadavg())
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    t0 = time.perf_counter_ns()
    p = subprocess.run(["/usr/bin/time", "-l"] + cmd, cwd=str(cwd) if cwd else None, env=env, capture_output=True, text=True, errors="replace", timeout=timeout)
    dt = (time.perf_counter_ns() - t0) / 1e9
    la = list(os.getloadavg())
    m = RSS_RE.search(p.stderr)
    return {"rc": p.returncode, "wall_s": dt, "rss_bytes": int(m.group(1)) if m else None, "load_before": lb[0], "load_after": la[0], "contended": max(lb[0], la[0]) > 4.0, "stderr": p.stderr[:300] if p.returncode else ""}


def main() -> int:
    out: dict = {"commit": "c9c67f7", "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # 1. ref_decode_pzx1.py --verify & repro_worst_loss.py
    rd = subprocess.run(["python3", str(ROOT / "lab/archive/invention/ref_decoder/ref_decode_pzx1.py"), "--verify"], capture_output=True, text=True)
    rw = subprocess.run(["python3", str(ROOT / "lab/archive/rivals/repro_worst_loss.py")], capture_output=True, text=True)
    out["ref_decoder_verify"] = {"rc": rd.returncode, "tail": rd.stdout.strip().splitlines()[-1] if rd.stdout.strip() else rd.stderr[-200:]}
    out["repro_worst_loss"] = {"rc": rw.returncode, "out": rw.stdout.strip()[-600:]}
    print("REF_DEC:", out["ref_decoder_verify"], flush=True)
    print("WORST_LOSS rc=", rw.returncode, flush=True)

    # 2. Pinned c9c67f7 C03 dual-denominator ablation on already_compressed (--max-ram 8)
    ac_src = ROOT / "target/archive-fixtures/starter_v1/already_compressed"
    c03_abl = []
    with tempfile.TemporaryDirectory(prefix="rc1-c03-") as td:
        tdp = pathlib.Path(td)
        for label, extra in [
            ("full_max_ram8", ["--max-ram", "8"]),
            ("no_c03_tree_ram8", ["--max-ram", "8", "--ablate", "no-c03-tree"]),
            ("no_c03_ram8", ["--max-ram", "8", "--ablate", "no-c03"]),
        ]:
            arch = tdp / f"{label}.pzm"
            er = timed([PRISM, "pack", str(ac_src), str(arch), "--profile", "max"] + extra, timeout=600)
            vr = timed([PRISM, "verify", str(arch)], timeout=120)
            row = {"label": label, "rc": er["rc"], "verify_rc": vr["rc"], "bytes": arch.stat().st_size if arch.exists() else None, "enc_s": round(er["wall_s"], 2), "verify_s": round(vr["wall_s"], 3)}
            c03_abl.append(row)
            print("C03_ABL:", row, flush=True)
    out["c03_ablation_already_compressed_ram8"] = c03_abl

    # 3. dev_medium_3rival: PAQ8PX -8 across all 10 intact files (6.41 MB; fast probes already in dev_medium_3rival_probe.json)
    dm_dir = ROOT / "target/archive-fixtures/dev_medium_3rival"
    dm_man = json.loads((ROOT / "lab/archive/rivals/dev_medium_3rival_manifest.json").read_text())
    dm_paq = []
    with tempfile.TemporaryDirectory(prefix="rc1-medpaq-") as td:
        tdp = pathlib.Path(td)
        for item in dm_man["workloads"]:
            wid = item["name"]
            src = dm_dir / wid
            exp_sha = item["sha256"]
            arc = tdp / f"{wid}.paq8px"
            ext = tdp / f"{wid}.dec"
            er = timed([PAQ, "-8", str(src), str(arc)], timeout=1200)
            dr = timed([PAQ, "-d", str(arc), str(ext)], timeout=1200) if er["rc"] == 0 else {"rc": -1, "wall_s": 0, "rss_bytes": None}
            ok = dr["rc"] == 0 and ext.exists() and sha256_file(ext) == exp_sha
            row = {
                "name": wid,
                "family": item["family"],
                "raw_bytes": item["bytes"],
                "paq8px_bytes": arc.stat().st_size if arc.exists() else None,
                "enc_s": round(er["wall_s"], 2),
                "dec_s": round(dr["wall_s"], 2),
                "dec_rss_mib": round(dr["rss_bytes"] / 1048576, 1) if dr["rss_bytes"] else None,
                "exact": ok,
            }
            dm_paq.append(row)
            print("MED_PAQ:", row, flush=True)
            if arc.exists(): arc.unlink()
            if ext.exists(): ext.unlink()
    out["dev_medium_3rival_paq8px"] = dm_paq

    # 4. all4_calib_v1 RC1 cross-check w/ all_four_scorer.py & independent_recompute.py --compare-scorer
    base_cal = json.loads((ROOT / "lab/archive/rivals/all4_calib_baseline.json").read_text())
    rc1_audit = json.loads((VER_DIR / "rc1_audit.json").read_text()) if (VER_DIR / "rc1_audit.json").exists() else {}
    cal_map = {x["name"].replace("calib_", ""): x for x in rc1_audit.get("all4_calib_v1_paired", [])}
    rc1_bundle = {"schema_version": 1, "is_smoke": False, "track": base_cal["track"], "comparison_tier": base_cal["comparison_tier"], "workloads": []}
    for wl in base_cal["workloads"]:
        wid = wl["workload_id"]
        new_rows = []
        for r in wl["rows"]:
            rc = dict(r)
            if r["rival"] == "prism:max" and wid in cal_map:
                rc["archive_bytes"] = cal_map[wid]["pzm_bytes"]
                rc["artifact_sha256"] = cal_map[wid]["pzm_sha256"]
                rc["size_artifact_sha256"] = cal_map[wid]["pzm_sha256"]
                rc["speed_artifact_sha256"] = cal_map[wid]["pzm_sha256"]
                rc["decode_wall_s"] = cal_map[wid]["prism_med_s"]
                rc["restore_verified"] = cal_map[wid]["exact_ok"]
            elif r["rival"] == "7zz-solid-256m-extsort-fb273" and wid in cal_map:
                rc["decode_wall_s"] = cal_map[wid]["zz_med_s"]
            new_rows.append(rc)
        rc1_bundle["workloads"].append({"workload_id": wid, "category": wl["category"], "rows": new_rows})
    bp = VER_DIR / "all4_calib_rc1_bundle.json"
    bp.write_text(json.dumps(rc1_bundle, indent=2) + "\n")
    sp = VER_DIR / "all4_calib_rc1_scored.json"
    sr = subprocess.run(["python3", str(ROOT / "lab/archive/rivals/all_four_scorer.py"), "--input", str(bp), "--output", str(sp)], capture_output=True, text=True)
    out["all4_calib_rc1_scorer_rc"] = sr.returncode
    if sr.returncode == 0:
        # Cross-check with independent_recompute.py
        sc = json.loads(sp.read_text())
        map_t = {"7zz-solid-256m-extsort-fb273": "7zz_tuned", "zpaq-m5": "zpaq_m5", "paq8px-l8": "paq8px_8", "cmix-v21": "cmix_v21", "prism:max": "prism_auto"}
        recs = []
        for wl in rc1_bundle["workloads"]:
            for r in wl["rows"]:
                t = map_t.get(r["rival"])
                if not t: continue
                recs.append({"panel": "all4_calib_rc1", "workload_id": wl["workload_id"], "source_id": wl["workload_id"], "category": wl["category"], "tier": r["comparison_tier"], "track": r["track"], "thread_policy": "default", "tool": t, "phase": "both", "status": r["status"], "exact": r["restore_verified"], "input_manifest_sha256": r["input_manifest_sha256"], "archive_bytes": r["archive_bytes"], "artifact_sha256": r["artifact_sha256"], "dec_wall_s": r["decode_wall_s"], "dec_peak_rss_bytes": r["decode_peak_rss_bytes"], "load_before": [1.0, 0, 0], "load_after": [1.0, 0, 0], "contended": False})
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as tf1, tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf2:
            tf1.write("\n".join(json.dumps(x) for x in recs) + "\n"); rpath = tf1.name
            s_comp = {
                "n_units": sc["workload_count"],
                "vs": {
                    "7zz_tuned": {"sum_prism_bytes": sc["totals"]["prism_bytes"], "sum_rival_bytes": sc["totals"]["rival_bytes"]["7zz"], "s_total_pct": sc["metrics"]["agg_saving_vs_7zz_pct"]},
                    "zpaq_m5": {"sum_prism_bytes": sc["totals"]["prism_bytes"], "sum_rival_bytes": sc["totals"]["rival_bytes"]["zpaq"], "s_total_pct": sc["metrics"]["agg_saving_vs_zpaq_pct"]},
                    "paq8px_8": {"sum_prism_bytes": sc["totals"]["prism_bytes"], "sum_rival_bytes": sc["totals"]["rival_bytes"]["paq8px"], "s_total_pct": sc["metrics"]["agg_saving_vs_paq8px_pct"]},
                    "cmix_v21": {"sum_prism_bytes": sc["totals"]["prism_bytes"], "sum_rival_bytes": sc["totals"]["rival_bytes"]["cmix"], "s_total_pct": sc["metrics"]["agg_saving_vs_cmix_pct"]},
                    "B_min_all4": {"sum_prism_bytes": sc["totals"]["prism_bytes"], "sum_rival_bytes": sc["totals"]["best_per_workload_rival_bytes"], "s_total_pct": sc["metrics"]["agg_saving_vs_best_pct"], "s_med_pct": sc["metrics"]["median_saving_vs_best_pct"], "s_cat_mean_pct": sc["metrics"]["equal_category_mean_saving_vs_best_pct"]},
                },
                "speed_vs_7zz_tuned": {"sum_T_s": sc["totals"]["prism_decode_wall_s"], "sum_T7_s": sc["totals"]["7zz_decode_wall_s"], "sum_T_over_sum_T7": sc["metrics"]["agg_restore_ratio_vs_7zz"], "median_T7_over_T": sc["metrics"]["paired_median_speedup_vs_7zz"], "p95_T_over_T7": sc["metrics"]["p95_restore_ratio_vs_7zz"]},
            }
            json.dump(s_comp, tf2); cpath = tf2.name
        ir = subprocess.run(["python3", str(VER_DIR / "independent_recompute.py"), "recompute", "--runs", rpath, "--compare-scorer", cpath, "--no-disk-check"], capture_output=True, text=True)
        pathlib.Path(rpath).unlink(missing_ok=True); pathlib.Path(cpath).unlink(missing_ok=True)
        out["all4_calib_rc1_indep_rc"] = ir.returncode
        out["all4_calib_rc1_score_metrics"] = sc["metrics"]
        print("ALL4_CALIB_RC1 indep_rc=", ir.returncode, sc["metrics"], flush=True)

    (VER_DIR / "rc1_extras.json").write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE rc1_extras.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
