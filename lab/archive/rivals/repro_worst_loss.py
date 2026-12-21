#!/usr/bin/env python3
"""Deterministic single-command reproducer for Prism's worst honest losses vs PAQ8PX -8.

Always runs the committed public 16 KiB unstructured JS case (public_fixture/worst_loss_code.js).
When present locally (or with --include-local), also reproduces the real-world calibration losses
(all4_calib_v1/02_code_file.js and all4_calib_v1/03_mixed_folder/).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_harness as bh

PRISM_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism")
PUBLIC_JS = HERE / "public_fixture" / "worst_loss_code.js"
LOCAL_CALIB = PRISM_ROOT / "pzm-archive" / "target" / "archive-fixtures" / "all4_calib_v1"
DEFAULT_PRISM_BIN = PRISM_ROOT / "pzm-archive" / "target" / "release" / "prism"


def select_cases(include_local: bool) -> List[Tuple[str, Path]]:
    if not PUBLIC_JS.exists():
        raise SystemExit(f"ERROR: Missing public worst-loss fixture: {PUBLIC_JS}")
    cases: List[Tuple[str, Path]] = [("public_worst_loss_code.js", PUBLIC_JS)]
    if include_local and LOCAL_CALIB.exists():
        for name in ("02_code_file.js", "03_mixed_folder"):
            p = LOCAL_CALIB / name
            if p.exists():
                cases.append((f"all4_calib/{name}", p))
    return cases


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce Prism's worst honest losses vs PAQ8PX -8")
    ap.add_argument("--prism-bin", default=str(DEFAULT_PRISM_BIN))
    ap.add_argument("--prism-rival", default="prism:max")
    ap.add_argument("--track", choices=("desktop", "codec"), default="desktop")
    ap.add_argument("--no-local", action="store_true", help="Run only the committed public JS case")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--output", default=None, help="Optional JSON report path")
    args = ap.parse_args()

    prism_bin = Path(args.prism_bin).resolve()
    missing = [n for n, p in [
        ("7zz", shutil.which("7zz")),
        ("zpaq", shutil.which("zpaq")),
        ("paq8px", str(bh.PAQ8PX_BIN) if bh.PAQ8PX_BIN.exists() else None),
        ("prism", str(prism_bin) if prism_bin.exists() else None),
    ] if not p]
    if missing:
        raise SystemExit(f"ERROR: Missing required binary/binaries: {', '.join(missing)}")

    cases = select_cases(include_local=not args.no_local)
    rivals = ["paq8px-l8", "7zz-solid-256m-extsort-fb273", "zpaq-m5", args.prism_rival]
    bh.check_disk_free_gib()

    td = Path(tempfile.mkdtemp(prefix="repro_worst_loss_"))
    report_cases = []
    try:
        print(f"{'Case':28s} {'Raw B':>7s} {'PAQ8PX-8':>9s} {'7zz-fb273':>10s} {'ZPAQ-m5':>8s} {'Prism':>8s} {'Loss vs PAQ':>18s} {'P/PAQ Dec(s)':>16s}")
        print("-" * 112)
        for label, src in cases:
            single = src.is_file()
            expected = bh.canonical_manifest(src)
            msha = bh.manifest_sha256(expected)
            raw_b = sum(v["size"] for v in expected.values() if v.get("type", "file") == "file")
            ctd = td / label.replace("/", "_")
            ctd.mkdir(parents=True, exist_ok=True)
            common_tar = None
            tar_sha = None
            if args.track == "codec" and not single:
                common_tar = ctd / "common.tar"
                bh.make_canonical_tar(src, common_tar, order="ext")
                tar_sha = bh.sha256_file(common_tar)

            by_rv = {}
            rows = []
            for rv in rivals:
                r = bh.run_rival(
                    rv, src, single, ctd, expected,
                    prism_bin=prism_bin, timeout_s=args.timeout,
                    track=args.track, comparison_tier="worst_loss_repro",
                    input_msha=msha, tar_stream_sha=tar_sha, common_tar=common_tar,
                )
                if r["status"] != "OK" or not r["restore_verified"]:
                    raise SystemExit(f"ERROR: {label}/{rv} failed: {r['status']} {r['restore_detail']}")
                by_rv[rv] = r
                rows.append(r)

            paq_b = by_rv["paq8px-l8"]["archive_bytes"]
            p_b = by_rv[args.prism_rival]["archive_bytes"]
            delta = p_b - paq_b
            pct = 100.0 * delta / paq_b
            p_dec = by_rv[args.prism_rival]["decode_wall_s"]
            paq_dec = by_rv["paq8px-l8"]["decode_wall_s"]
            print(
                f"{label:28s} {raw_b:>7,} {paq_b:>9,} {by_rv['7zz-solid-256m-extsort-fb273']['archive_bytes']:>10,} "
                f"{by_rv['zpaq-m5']['archive_bytes']:>8,} {p_b:>8,} "
                f"{delta:>+7,} B ({pct:>+5.1f}%) {p_dec:>6.3f}/{paq_dec:<6.2f}s",
                flush=True,
            )
            report_cases.append({"case": label, "raw_bytes": raw_b, "prism_minus_paq8px_bytes": delta, "prism_vs_paq8px_pct": round(pct, 2), "rows": rows})

        if args.output:
            out_p = Path(args.output)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps({
                "schema_version": 1,
                "is_smoke": True,
                "track": args.track,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "cases": report_cases,
            }, indent=2) + "\n", encoding="utf-8")
            print(f"\nSaved {out_p}")
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
