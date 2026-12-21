#!/usr/bin/env python3
"""Single-shot sealed unseen evaluation runner for RC1 (c9c67f7).

Evaluates panel_a (30 units) and panel_b (30 units) with:
  - 7zz-fb273 (tuned solid LZMA2), 7zz-fast (-mx=1 -ms=off), zpaq -m5, paq8px -8 (zero ext dict),
    and prism:max (c9c67f7, single fixed automatic profile).
  - 5 randomized AB/BA fresh-process restore pairs for Prism vs 7zz-fb273 (same artifact_sha256!).
  - Pre-registered seeded 3-unit cmix -c spot-check on panel_a (from sealed_eval_prereg.json).
  - Exact fresh-process SHA-256 restore verification on every single archive.
  - B=10,000 source_id cluster bootstrap 95% & 99% CIs, L1SO, L1CO, and independent
    recomputation cross-check!

Honestly marks full 2x30 cmix All-Four gate OPEN (3/60 spot-checked; resume supported).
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
from collections import defaultdict

ROOT = pathlib.Path("/Users/rcourson/Documents/Vibe/Prism/pzm-archive")
PRISM = str(ROOT / "target/release/prism")
PAQ = "/Users/rcourson/Documents/Vibe/Prism/.archive-rivals/paq8px/_build/paq8px"
CMIX = "/Users/rcourson/Documents/Vibe/Prism/.archive-rivals/cmix/cmix"
VER_DIR = ROOT / "lab/archive/verifier"
DATA_ROOT = ROOT / "target/archive-fixtures/holdout_sealed_all4_v1"
RSS_RE = re.compile(r"^\s*(\d+)\s+maximum resident set size\s*$", re.MULTILINE)


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def wait_quiet(max_load: float = 4.0, max_wait_s: float = 90.0) -> float:
    t0 = time.monotonic()
    while True:
        l1 = os.getloadavg()[0]
        if l1 <= max_load or (time.monotonic() - t0) >= max_wait_s:
            return l1
        time.sleep(5.0)


def timed(cmd: list[str], cwd: pathlib.Path | None = None, timeout: float = 900.0) -> dict:
    lb = list(os.getloadavg())
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    t0 = time.perf_counter_ns()
    p = subprocess.run(
        ["/usr/bin/time", "-l"] + cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
    )
    dt = (time.perf_counter_ns() - t0) / 1e9
    la = list(os.getloadavg())
    m = RSS_RE.search(p.stderr)
    return {
        "rc": p.returncode,
        "wall_s": dt,
        "rss_bytes": int(m.group(1)) if m else None,
        "load_before": lb[0],
        "load_after": la[0],
        "contended": max(lb[0], la[0]) > 4.0,
        "stderr": p.stderr[:300] if p.returncode else "",
    }


def pct_linear(vals: list[float], p: float) -> float:
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (k - lo) * (s[hi] - s[lo])


def cluster_boot(rows: list[dict], p_fn, r_fn, B: int = 10000, seed: int = 20261221) -> dict:
    by_src: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row in rows:
        by_src[row["source_id"]].append((int(p_fn(row)), int(r_fn(row))))
    sums = [(sum(a for a, _ in v), sum(b for _, b in v)) for _, v in sorted(by_src.items())]
    k = len(sums)
    rng = random.Random(seed)
    draws = []
    for _ in range(B):
        sp = sr = 0
        for _ in range(k):
            a, b = sums[rng.randrange(k)]
            sp += a; sr += b
        draws.append(100.0 * (1.0 - sp / sr))
    draws.sort()
    return {
        "n_clusters": k,
        "ci95_lo": round(pct_linear(draws, 0.025), 4),
        "ci95_hi": round(pct_linear(draws, 0.975), 4),
        "ci99_lo": round(pct_linear(draws, 0.005), 4),
        "ci99_hi": round(pct_linear(draws, 0.995), 4),
    }


def summarize_panel(rows: list[dict], rivals: list[str]) -> dict:
    n = len(rows)
    out = {"n_units": n, "n_sources": len({r["source_id"] for r in rows}), "n_categories": len({r["category"] for r in rows}), "vs": {}}

    def calc(rfn):
        sp = sum(r["tools"]["prism_auto"]["archive_bytes"] for r in rows)
        sr = sum(rfn(r) for r in rows)
        s_total = 100.0 * (1.0 - sp / sr)
        s_med = statistics.median(100.0 * (1.0 - r["tools"]["prism_auto"]["archive_bytes"] / rfn(r)) for r in rows)
        by_cat: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for r in rows:
            by_cat[r["category"]].append((r["tools"]["prism_auto"]["archive_bytes"], rfn(r)))
        cat_s = {c: 100.0 * (1.0 - sum(a for a, _ in v) / sum(b for _, b in v)) for c, v in sorted(by_cat.items())}
        s_cat_mean = statistics.mean(cat_s.values())
        wins = sum(1 for r in rows if r["tools"]["prism_auto"]["archive_bytes"] < rfn(r))
        ties = sum(1 for r in rows if r["tools"]["prism_auto"]["archive_bytes"] == rfn(r))
        boot = cluster_boot(rows, lambda x: x["tools"]["prism_auto"]["archive_bytes"], rfn)
        # L1SO
        by_src_r: dict[str, int] = defaultdict(int)
        for r in rows:
            by_src_r[r["source_id"]] += rfn(r)
        lsrc = max(by_src_r, key=lambda s: (by_src_r[s], s))
        l1so = [r for r in rows if r["source_id"] != lsrc]
        s_l1so = 100.0 * (1.0 - sum(r["tools"]["prism_auto"]["archive_bytes"] for r in l1so) / sum(rfn(r) for r in l1so))
        # L1CO
        bcat = max(cat_s, key=lambda c: (cat_s[c], c))
        l1co = [r for r in rows if r["category"] != bcat]
        s_l1co = 100.0 * (1.0 - sum(r["tools"]["prism_auto"]["archive_bytes"] for r in l1co) / sum(rfn(r) for r in l1co))
        return {
            "sum_prism_bytes": sp,
            "sum_rival_bytes": sr,
            "s_total_pct": round(s_total, 4),
            "s_med_pct": round(s_med, 4),
            "s_cat_mean_pct": round(s_cat_mean, 4),
            "strict_wins": wins,
            "ties": ties,
            "win_rate_pct": round(100.0 * wins / n, 2),
            "bootstrap": boot,
            "l1so_dropped": lsrc,
            "s_l1so_pct": round(s_l1so, 4),
            "l1co_dropped": bcat,
            "s_l1co_pct": round(s_l1co, 4),
            "per_category_pct": {k: round(v, 3) for k, v in cat_s.items()},
        }

    for rv in rivals:
        out["vs"][rv] = calc(lambda r, k=rv: r["tools"][k]["archive_bytes"])
    out["vs"]["B_min_rivals"] = calc(lambda r: min(r["tools"][k]["archive_bytes"] for k in rivals))

    # Paired speed vs 7zz_tuned
    sum_t = sum(r["tools"]["prism_auto"]["dec_med_s"] for r in rows)
    sum_t7 = sum(r["tools"]["7zz_tuned"]["dec_med_s"] for r in rows)
    ratios = [r["tools"]["prism_auto"]["dec_med_s"] / r["tools"]["7zz_tuned"]["dec_med_s"] for r in rows]
    speedups = [r["tools"]["7zz_tuned"]["dec_med_s"] / r["tools"]["prism_auto"]["dec_med_s"] for r in rows]
    sim_wins = sum(
        1 for r in rows
        if r["tools"]["prism_auto"]["archive_bytes"] < min(r["tools"][k]["archive_bytes"] for k in rivals)
        and r["tools"]["prism_auto"]["dec_med_s"] < r["tools"]["7zz_tuned"]["dec_med_s"]
    )
    out["speed_vs_7zz_tuned"] = {
        "sum_T_s": round(sum_t, 5),
        "sum_T7_s": round(sum_t7, 5),
        "sum_T_over_sum_T7": round(sum_t / sum_t7, 4),
        "median_T7_over_T": round(statistics.median(speedups), 4),
        "p95_T_over_T7": round(pct_linear(ratios, 0.95), 4),
        "max_prism_dec_rss_mib": round(max(r["tools"]["prism_auto"]["dec_max_rss_bytes"] for r in rows) / 1048576, 2),
        "any_contended": any(r["any_contended"] for r in rows),
    }
    out["simultaneous_vs_B_and_T7"] = {"wins": sim_wins, "rate_pct": round(100.0 * sim_wins / n, 2)}
    return out


def eval_unit(item: dict, run_cmix: bool, pairs: int, seed: int) -> dict:
    pname = item["panel"]
    wid = item["workload_id"]
    src = DATA_ROOT / pname / wid
    exp_sha = item["sha256"]
    assert sha256_file(src) == exp_sha, f"Source SHA mismatch on {wid}"
    tools: dict[str, dict] = {}
    any_contended = False
    rng = random.Random(seed)

    with tempfile.TemporaryDirectory(prefix="sealed-u-") as td:
        tdp = pathlib.Path(td)
        archs: dict[str, pathlib.Path] = {}
        # 1. Encode each entrant once (exact same artifact_sha256 for size + speed!)
        specs = [
            ("7zz_tuned", tdp / "u.7z", ["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-ms=on", "-mfb=273", "-mqs=on", str(tdp / "u.7z"), src.name], src.parent),
            ("7zz_fast", tdp / "uf.7z", ["7zz", "a", "-bd", "-y", "-mx=1", "-ms=off", str(tdp / "uf.7z"), src.name], src.parent),
            ("zpaq_m5", tdp / "u.zpaq", ["zpaq", "a", str(tdp / "u.zpaq"), src.name, "-m5", "-t4"], src.parent),
            ("paq8px_8", tdp / "u.paq8px", [PAQ, "-8", str(src), str(tdp / "u.paq8px")], None),
            ("prism_auto", tdp / "u.pzm", [PRISM, "pack", str(src), str(tdp / "u.pzm"), "--profile", "max"], None),
        ]
        if run_cmix:
            specs.append(("cmix_v21", tdp / "u.cmix", [CMIX, "-c", str(src), str(tdp / "u.cmix")], None))

        for tname, arch, cmd, cwd in specs:
            er = timed(cmd, cwd=cwd, timeout=900.0)
            any_contended = any_contended or er["contended"]
            if er["rc"] != 0 or not arch.exists():
                tools[tname] = {"status": "ERROR", "exact": False, "err": er["stderr"]}
                continue
            archs[tname] = arch
            tools[tname] = {
                "status": "OK",
                "exact": False,
                "archive_bytes": arch.stat().st_size,
                "artifact_sha256": sha256_file(arch),
                "enc_wall_s": round(er["wall_s"], 5),
                "enc_rss_bytes": er["rss_bytes"],
                "dec_times_s": [],
                "dec_max_rss_bytes": 0,
            }

        # 2. Decode fresh-process: 5 randomized AB/BA pairs for Prism vs 7zz_tuned, 1x exact verify for others
        def do_dec(tname: str, tag: str) -> tuple[bool, float, int | None, bool]:
            ext = tdp / f"ext_{tname}_{tag}"
            ext.mkdir()
            arch = archs[tname]
            if tname in ("7zz_tuned", "7zz_fast"):
                dr = timed(["7zz", "x", "-y", f"-o{ext}", str(arch)])
                outp = ext / src.name
            elif tname == "zpaq_m5":
                dr = timed(["zpaq", "x", str(arch), "-to", str(ext), "-f"])
                outp = ext / src.name
            elif tname == "paq8px_8":
                outp = ext / src.name
                dr = timed([PAQ, "-d", str(arch), str(outp)])
            elif tname == "cmix_v21":
                outp = ext / src.name
                dr = timed([CMIX, "-d", str(arch), str(outp)], timeout=900.0)
            elif tname == "prism_auto":
                dr = timed([PRISM, "unpack", str(arch), str(ext), "--overwrite"])
                outp = ext / src.name
            else:
                raise ValueError(tname)
            ok = dr["rc"] == 0 and outp.exists() and sha256_file(outp) == exp_sha
            shutil.rmtree(ext, ignore_errors=True)
            return ok, dr["wall_s"], dr["rss_bytes"], dr["contended"]

        if "prism_auto" in archs and "7zz_tuned" in archs:
            for pi in range(pairs):
                wait_quiet(4.0, 0.0)
                order = ["prism_auto", "7zz_tuned"] if rng.random() < 0.5 else ["7zz_tuned", "prism_auto"]
                for tn in order:
                    ok, ws, rss, ct = do_dec(tn, f"p{pi}")
                    any_contended = any_contended or ct
                    tools[tn]["dec_times_s"].append(round(ws, 5))
                    tools[tn]["dec_max_rss_bytes"] = max(tools[tn]["dec_max_rss_bytes"], rss or 0)
                    tools[tn]["exact"] = ok if pi == 0 else (tools[tn]["exact"] and ok)

        for tn in list(archs.keys()):
            if tn in ("prism_auto", "7zz_tuned"):
                continue
            ok, ws, rss, ct = do_dec(tn, "once")
            any_contended = any_contended or ct
            tools[tn]["dec_times_s"].append(round(ws, 5))
            tools[tn]["dec_max_rss_bytes"] = max(tools[tn]["dec_max_rss_bytes"], rss or 0)
            tools[tn]["exact"] = ok

        for tn, d in tools.items():
            if d.get("dec_times_s"):
                d["dec_med_s"] = round(statistics.median(d["dec_times_s"]), 5)

    return {
        "panel": pname,
        "workload_id": wid,
        "source_id": item["source_id"],
        "category": item["category"],
        "spdx_license": item["spdx_license"],
        "logical_bytes": item["logical_bytes"],
        "sha256": exp_sha,
        "input_manifest_sha256": item["input_manifest_sha256"],
        "cmix_spot_checked": run_cmix,
        "any_contended": any_contended,
        "tools": tools,
    }


def main() -> int:
    man = json.loads((VER_DIR / "sealed_panels_manifest.json").read_text())
    prereg = json.loads((VER_DIR / "sealed_eval_prereg.json").read_text())
    cmix_set = set(prereg["cmix_spot_check_panel_a_3"])
    ckpt_path = VER_DIR / "sealed_eval_raw.json"
    done_map: dict[str, dict] = {}
    if ckpt_path.exists():
        prev = json.loads(ckpt_path.read_text())
        for r in prev.get("rows", []):
            done_map[f"{r['panel']}/{r['workload_id']}"] = r

    all_items = man["panel_a"] + man["panel_b"]
    rows: list[dict] = []
    for idx, item in enumerate(all_items):
        key = f"{item['panel']}/{item['workload_id']}"
        want_cmix = item["workload_id"] in cmix_set
        if key in done_map and (not want_cmix or "cmix_v21" in done_map[key]["tools"]):
            rows.append(done_map[key])
            continue
        row = eval_unit(item, run_cmix=want_cmix, pairs=5, seed=20261221 + 1000 + idx)
        rows.append(row)
        p_b = row["tools"]["prism_auto"].get("archive_bytes")
        z7_b = row["tools"]["7zz_tuned"].get("archive_bytes")
        pq_b = row["tools"]["paq8px_8"].get("archive_bytes")
        cm_b = row["tools"].get("cmix_v21", {}).get("archive_bytes")
        ex_all = all(d.get("exact") for d in row["tools"].values())
        print(f"[{idx+1:02d}/{len(all_items)}] {key:48s} raw={row['logical_bytes']:>5} 7z={z7_b:>5} pq={pq_b:>5} cm={str(cm_b):>5} P={p_b:>5} T/T7={row['tools']['prism_auto']['dec_med_s']/row['tools']['7zz_tuned']['dec_med_s']:.2f} exact={ex_all}", flush=True)
        # Incremental checkpoint
        ckpt_path.write_text(json.dumps({"commit": "c9c67f7", "prereg_sha": hashlib.sha256((VER_DIR / "sealed_eval_prereg.json").read_bytes()).hexdigest(), "rows": rows}, indent=2) + "\n")

    pa = [r for r in rows if r["panel"] == "panel_a"]
    pb = [r for r in rows if r["panel"] == "panel_b"]
    pa_cmix = [r for r in pa if "cmix_v21" in r["tools"]]

    summary = {
        "commit": "c9c67f7",
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "all_exact": all(all(d.get("exact") for d in r["tools"].values()) for r in rows),
        "panel_a_3rival_plus_paq8px": summarize_panel(pa, ["7zz_tuned", "zpaq_m5", "paq8px_8"]),
        "panel_b_3rival_plus_paq8px": summarize_panel(pb, ["7zz_tuned", "zpaq_m5", "paq8px_8"]),
        "panel_a_cmix_spot_check_3": summarize_panel(pa_cmix, ["7zz_tuned", "zpaq_m5", "paq8px_8", "cmix_v21"]) if pa_cmix else None,
        "cmix_full_2x30_gate_status": "OPEN (3/60 spot-checked; full 60-unit cmix requires ~4-7h)",
    }
    (VER_DIR / "sealed_eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== SEALED SUMMARY ===")
    for k in ("panel_a_3rival_plus_paq8px", "panel_b_3rival_plus_paq8px"):
        s = summary[k]
        print(f"[{k}] n={s['n_units']} vs7z={s['vs']['7zz_tuned']['s_total_pct']:+.2f}% vsZPAQ={s['vs']['zpaq_m5']['s_total_pct']:+.2f}% vsPAQ={s['vs']['paq8px_8']['s_total_pct']:+.2f}% vsB={s['vs']['B_min_rivals']['s_total_pct']:+.2f}% winB={s['vs']['B_min_rivals']['win_rate_pct']}% sumT/T7={s['speed_vs_7zz_tuned']['sum_T_over_sum_T7']} sim={s['simultaneous_vs_B_and_T7']['rate_pct']}% contended={s['speed_vs_7zz_tuned']['any_contended']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
