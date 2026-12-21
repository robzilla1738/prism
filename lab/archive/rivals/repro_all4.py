#!/usr/bin/env python3
"""Single-command fresh-checkout reproducibility CLI for All-Four + Prism (§7).

Runs 7-Zip (tuned + fast-extract), ZPAQ (-m5), PAQ8PX (-8), cmix (-c), and
Prism on a file, folder, or multi-workload fixture directory (manifest.json),
verifies 100% byte-exact fresh-process restoration, prints archive SHA-256 +
bytes + end-to-end timings, fails loudly if ANY rival binary is missing
(unless --allow-missing is explicitly passed for fast CI smoke), scores via
all_four_scorer.py, and cross-checks independent_recompute.py.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import all_four_scorer as sc
import bench_harness as bh

PRISM_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism")
PUBLIC_FIXTURE = HERE / "public_fixture"
DEFAULT_INPUT = PUBLIC_FIXTURE if PUBLIC_FIXTURE.exists() else (
    PRISM_ROOT / "pzm-archive" / "target" / "archive-fixtures" / "all4_calib_v1" / "01_masked_binary.bin"
)
DEFAULT_PRISM_BIN = PRISM_ROOT / "pzm-archive" / "target" / "release" / "prism"
INDEP_RECOMPUTE = PRISM_ROOT / "pzm-archive" / "lab" / "archive" / "verifier" / "independent_recompute.py"

TOOL_MAP = {
    "7zz-solid-256m-extsort-fb273": "7zz_tuned",
    "zpaq-m5": "zpaq_m5",
    "paq8px-l8": "paq8px_8",
    "cmix-v21": "cmix_v21",
}


def _load_list(val) -> list[float]:
    if isinstance(val, dict):
        return [float(val.get("load1", 0.0)), float(val.get("load5", 0.0)), float(val.get("load15", 0.0))]
    if isinstance(val, list):
        return [float(x) for x in val]
    return [float(val)] if val is not None else [0.0]


def bundle_to_indep_records(bundle: dict, panel: str = "repro") -> dict:
    """Convert bench_harness/all_four_scorer bundle into independent_recompute.py JSON records."""
    records = []
    for wl in bundle["workloads"]:
        wid = wl["workload_id"]
        cat = wl.get("category", wid)
        for r in wl["rows"]:
            if r.get("is_fast_extract_7zz"):
                continue
            rid = r["rival"]
            tool = "prism_auto" if rid.startswith("prism") else TOOL_MAP.get(rid)
            if not tool:
                continue
            lb_list = _load_list(r.get("load_before"))
            la_list = _load_list(r.get("load_after"))
            records.append({
                "panel": panel,
                "workload_id": wid,
                "source_id": wl.get("source_id", wid),
                "category": cat,
                "tier": r.get("comparison_tier", bundle["comparison_tier"]),
                "track": r.get("track", bundle["track"]),
                "thread_policy": "default",
                "tool": tool,
                "phase": "both",
                "status": r.get("status"),
                "exact": r.get("restore_verified") is True,
                "input_manifest_sha256": r.get("input_manifest_sha256"),
                "archive_bytes": r.get("archive_bytes"),
                "artifact_sha256": r.get("artifact_sha256"),
                "dec_wall_s": r.get("decode_wall_s"),
                "dec_peak_rss_bytes": r.get("decode_peak_rss_bytes"),
                "load_before": lb_list,
                "load_after": la_list,
                "contended": max(lb_list[0], la_list[0]) > 4.0,
            })
    return {"records": records}


def scorer_to_indep_compare(scorer_out: dict) -> dict:
    """Map all_four_scorer.py report fields onto independent_recompute.py diff_against_scorer keys."""
    tot = scorer_out["totals"]
    met = scorer_out["metrics"]
    wls = scorer_out["workloads"]
    p_bytes = tot["prism_bytes"]
    rb = tot["rival_bytes"]
    return {
        "n_units": scorer_out["workload_count"],
        "vs": {
            "7zz_tuned": {"sum_prism_bytes": p_bytes, "sum_rival_bytes": rb["7zz"], "s_total_pct": met["agg_saving_vs_7zz_pct"]},
            "zpaq_m5": {"sum_prism_bytes": p_bytes, "sum_rival_bytes": rb["zpaq"], "s_total_pct": met["agg_saving_vs_zpaq_pct"]},
            "paq8px_8": {"sum_prism_bytes": p_bytes, "sum_rival_bytes": rb["paq8px"], "s_total_pct": met["agg_saving_vs_paq8px_pct"]},
            "cmix_v21": {"sum_prism_bytes": p_bytes, "sum_rival_bytes": rb["cmix"], "s_total_pct": met["agg_saving_vs_cmix_pct"]},
            "B_min_all4": {
                "sum_prism_bytes": p_bytes,
                "sum_rival_bytes": tot["best_per_workload_rival_bytes"],
                "strict_wins": sum(1 for w in wls if w["size_win_vs_best"]),
                "s_total_pct": met["agg_saving_vs_best_pct"],
                "s_med_pct": met["median_saving_vs_best_pct"],
                "s_cat_mean_pct": met["equal_category_mean_saving_vs_best_pct"],
            },
        },
        "speed_vs_7zz_tuned": {
            "sum_T_s": tot["prism_decode_wall_s"],
            "sum_T7_s": tot["7zz_decode_wall_s"],
            "sum_T_over_sum_T7": met["agg_restore_ratio_vs_7zz"],
            "median_T7_over_T": met["paired_median_speedup_vs_7zz"],
            "p95_T_over_T7": met["p95_restore_ratio_vs_7zz"],
        },
        "simultaneous": {
            "wins_vs_B_and_T7": sum(1 for w in wls if w["simul_win_vs_7zz"]),
            "wins_vs_B_and_min_all4_T": sum(1 for w in wls if w["simul_win_vs_all4"]),
        },
    }


def resolve_rivals(prism_bin: Path, prism_rival: str, skip_cmix: bool, allow_missing: bool) -> Tuple[List[str], List[str]]:
    candidates = [
        ("7zz", shutil.which("7zz"), ["7zz-solid-256m-extsort-fb273", "7zz-fast-ms-off"]),
        ("zpaq", shutil.which("zpaq"), ["zpaq-m5"]),
        ("paq8px", str(bh.PAQ8PX_BIN) if bh.PAQ8PX_BIN.exists() else None, ["paq8px-l8"]),
    ]
    if not skip_cmix:
        candidates.append(("cmix", str(bh.CMIX_BIN) if bh.CMIX_BIN.exists() else None, ["cmix-v21"]))
    candidates.append(("prism", str(prism_bin) if prism_bin.exists() else None, [prism_rival]))

    missing = [name for name, path, _ in candidates if not path]
    if missing and not allow_missing:
        raise SystemExit(f"ERROR: Missing required rival binary/binaries: {', '.join(missing)}")
    rivals: List[str] = []
    for name, path, ids in candidates:
        if path:
            rivals.extend(ids)
        else:
            print(f"WARN: Skipping missing binary '{name}' (--allow-missing set; partial smoke only)", file=sys.stderr)
    if not rivals:
        raise SystemExit("ERROR: Zero available binaries to run.")
    return rivals, missing


def discover_workloads(target: Path) -> List[Tuple[str, str, Path]]:
    mf = target / "manifest.json"
    if target.is_dir() and mf.exists():
        data = json.loads(mf.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "workloads" in data:
            return [(w["path"], w.get("category", w["path"]), target / w["path"]) for w in data["workloads"]]
    return [(target.name, target.name, target)]


def main() -> int:
    ap = argparse.ArgumentParser(description="Single-command All-Four + Prism reproducibility CLI")
    ap.add_argument("--fixture", "--input", dest="input", default=str(DEFAULT_INPUT),
                    help="Fixture directory (with manifest.json), single file, or folder")
    ap.add_argument("--prism-bin", default=str(DEFAULT_PRISM_BIN))
    ap.add_argument("--prism-rival", default="prism:max")
    ap.add_argument("--track", choices=("desktop", "codec"), default="desktop")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--skip-cmix", action="store_true", help="Fast smoke mode omitting cmix (incomplete bundle)")
    ap.add_argument("--allow-missing", action="store_true", help="Allow missing rival binaries for CI smoke")
    ap.add_argument("--output", default=None, help="Optional JSON bundle output path")
    args = ap.parse_args()

    prism_bin = Path(args.prism_bin).resolve()
    target = Path(args.input).resolve()
    if not target.exists():
        raise SystemExit(f"ERROR: Fixture/input not found: {target}")
    rivals, missing = resolve_rivals(prism_bin, args.prism_rival, args.skip_cmix, args.allow_missing)
    bh.check_disk_free_gib()

    partial = args.skip_cmix or bool(missing)
    workloads = discover_workloads(target)
    td = Path(tempfile.mkdtemp(prefix="repro_all4_"))
    try:
        out_wls = []
        print(f"{'Workload':22s} {'Rival':30s} {'Bytes':>10s} {'SHA-256[:12]':>12s} {'Enc(s)':>8s} {'Dec(s)':>8s} {'Ver(s)':>7s} {'OK':>5s}")
        print("-" * 110)
        for wid, cat, src in workloads:
            single = src.is_file()
            expected = bh.canonical_manifest(src)
            msha = bh.manifest_sha256(expected)
            wl_td = td / wid.replace("/", "_")
            wl_td.mkdir(parents=True, exist_ok=True)
            common_tar = None
            tar_sha = None
            if args.track == "codec" and not single:
                common_tar = wl_td / "common.tar"
                bh.make_canonical_tar(src, common_tar, order="ext")
                tar_sha = bh.sha256_file(common_tar)

            rows = []
            for rv in rivals:
                r = bh.run_rival(
                    rv, src, single, wl_td, expected,
                    prism_bin=prism_bin, timeout_s=args.timeout,
                    track=args.track, comparison_tier="all4_panel_encode",
                    input_msha=msha, tar_stream_sha=tar_sha, common_tar=common_tar,
                )
                rows.append(r)
                asha = (r.get("artifact_sha256") or "-")[:12]
                b_str = f"{r['archive_bytes']:,}" if r["archive_bytes"] is not None else "ERR"
                e_str = f"{r['encode_wall_s']:.4f}" if r["encode_wall_s"] is not None else "-"
                d_str = f"{r['decode_wall_s']:.4f}" if r["decode_wall_s"] is not None else "-"
                v_str = f"{r['verify_wall_s']:.4f}" if r["verify_wall_s"] is not None else "-"
                print(f"{wid:22s} {rv:30s} {b_str:>10s} {asha:>12s} {e_str:>8s} {d_str:>8s} {v_str:>7s} {str(r['restore_verified']):>5s}", flush=True)
                if r["status"] != "OK" or not r["restore_verified"]:
                    raise SystemExit(f"ERROR: {wid}/{rv} failed: {r['status']} {r['restore_detail']}")
            out_wls.append({"workload_id": wid, "category": cat, "rows": rows})

        bundle = {
            "schema_version": 1,
            "is_smoke": partial,
            "track": args.track,
            "comparison_tier": "all4_panel_encode",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "workloads": out_wls,
        }
        scorer_out = None
        if not partial:
            scorer_out = sc.validate_and_score(bundle)
            bundle["score_report"] = scorer_out
            print(f"\nall_four_scorer.py: {scorer_out['verdict']} | T/T7={scorer_out['metrics']['agg_restore_ratio_vs_7zz']} | vs_best={scorer_out['metrics']['agg_saving_vs_best_pct']}%")
        else:
            print(f"\nNote: partial smoke (skip_cmix={args.skip_cmix}, missing={missing}); all_four_scorer.py rejects incomplete bundles.")

        out_path = Path(args.output) if args.output else (td / "bundle.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")

        if not partial and INDEP_RECOMPUTE.exists():
            recs_tmp = td / "indep_records.json"
            sc_tmp = td / "indep_scorer.json"
            recs_tmp.write_text(json.dumps(bundle_to_indep_records(bundle), indent=2) + "\n", encoding="utf-8")
            sc_tmp.write_text(json.dumps(scorer_to_indep_compare(scorer_out), indent=2) + "\n", encoding="utf-8")
            chk = subprocess.run(
                [sys.executable, str(INDEP_RECOMPUTE), "recompute", "--runs", str(recs_tmp), "--compare-scorer", str(sc_tmp), "--no-disk-check"],
                capture_output=True, text=True,
            )
            print(f"independent_recompute.py rc={chk.returncode}: {(chk.stdout + chk.stderr).strip()[:300]}")
            if chk.returncode != 0:
                return chk.returncode
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
