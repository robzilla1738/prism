#!/usr/bin/env python3
"""Per-file & per-category byte-gap decomposition on starter_v1.

Produces lab/archive/rivals/starter_gap_analysis.json.
Strict rules: HF_HUB_OFFLINE=1, zero model weights, read-only on starter_v1.
"""

from __future__ import annotations

import collections
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Dict, List

PRISM_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism")
STARTER = PRISM_ROOT / "pzm-archive" / "target" / "archive-fixtures" / "starter_v1"
PRISM_BIN = PRISM_ROOT / "pzm-archive" / "target" / "release" / "prism"
PREFLATE_WRAP = PRISM_ROOT / ".archive-rivals" / "preflate-rs" / "target" / "release" / "preflate-wrap"
OUT_JSON = PRISM_ROOT / "pzm-archive" / "lab" / "archive" / "rivals" / "starter_gap_analysis.json"

ENV = dict(os.environ, HF_HUB_OFFLINE="1", LC_ALL="C", TZ="UTC")


def run_ok(cmd: List[str], cwd: Path | None = None, stdout_path: Path | None = None, timeout: int = 300) -> float:
    t0 = time.perf_counter()
    if stdout_path is not None:
        with stdout_path.open("wb") as f:
            subprocess.run(cmd, cwd=cwd, env=ENV, stdout=f, stderr=subprocess.DEVNULL, check=True, timeout=timeout)
    else:
        subprocess.run(cmd, cwd=cwd, env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=timeout)
    return time.perf_counter() - t0


def byte_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    c = collections.Counter(data)
    n = len(data)
    return -sum((v / n) * math.log2(v / n) for v in c.values())


def ord_category(rel: str) -> str:
    ext = Path(rel).suffix.lower()
    if ext == ".rs":
        return "code_rust"
    if ext == ".py":
        return "code_python"
    if ext == ".js":
        return "code_js"
    if ext == ".ts":
        return "code_ts"
    if ext == ".go":
        return "code_go"
    if ext == ".c":
        return "code_c"
    if ext in (".html", ".md", ".css"):
        return "docs_html_md_css"
    if ext == ".json":
        return "data_json"
    if ext == ".csv":
        return "data_csv"
    if ext in (".sqlite", ".db"):
        return "db_sqlite"
    if ext == ".log":
        return "logs"
    if ext == ".bmp":
        return "img_bmp"
    if ext == ".wav":
        return "audio_wav"
    if ext == ".svg":
        return "vec_svg"
    if ext == ".ttf":
        return "font_ttf"
    return "other"


def ac_category(rel: str) -> str:
    top = rel.split("/", 1)[0]
    if top == "office":
        return "office_ooxml"
    if top == "pdf":
        return "pdf"
    if top == "gz":
        return "gz_and_tgz"
    if top == "zips":
        return "zips_epub_jar"
    if rel.startswith("images/png/"):
        return "png"
    if rel.startswith("images/jpeg/"):
        return "jpeg"
    if rel == "control_csprng.bin":
        return "control_csprng"
    return "other"


def compress_7z_single(src: Path, td: Path) -> int:
    out = td / "s.7z"
    out.unlink(missing_ok=True)
    run_ok(["7zz", "a", "-bd", "-y", "-mx=9", "-md=64m", "-mfb=273", str(out), str(src)])
    return out.stat().st_size


def compress_zpaq_single(src: Path, td: Path) -> int:
    out = td / "s.zpaq"
    out.unlink(missing_ok=True)
    run_ok(["zpaq", "a", str(out), src.name, "-m5", "-threads", "4"], cwd=src.parent)
    return out.stat().st_size


def compress_prism_pack(src: Path, td: Path, profile: str = "dense") -> int:
    out = td / "s.pzm"
    out.unlink(missing_ok=True)
    run_ok([str(PRISM_BIN), "pack", str(src), str(out), "--profile", profile])
    return out.stat().st_size


def compress_prism_v7(src: Path, td: Path, level: int = 22) -> int | None:
    out = td / "s.pzs"
    out.unlink(missing_ok=True)
    try:
        run_ok([str(PRISM_BIN), "compress", str(src), str(out), "--v7", "-l", str(level)])
        return out.stat().st_size
    except Exception:
        return None


def analyze_ordinary(td: Path) -> dict:
    root = STARTER / "ordinary_folder"
    files = sorted(p for p in root.rglob("*") if p.is_file())
    by_cat: Dict[str, List[Path]] = collections.defaultdict(list)
    for p in files:
        by_cat[ord_category(p.relative_to(root).as_posix())].append(p)

    def do_file(idx_p):
        idx, p = idx_p
        wdir = td / f"of_{idx}"
        wdir.mkdir(parents=True, exist_ok=True)
        try:
            rel = p.relative_to(root).as_posix()
            cat = ord_category(rel)
            data = p.read_bytes()
            sz = len(data)
            s7 = compress_7z_single(p, wdir)
            szp = compress_zpaq_single(p, wdir)
            spzm = compress_prism_pack(p, wdir, "dense")
            sv7 = compress_prism_v7(p, wdir, 22)
            sflac = None
            if p.suffix.lower() == ".wav":
                fo = wdir / "s.flac"; fo.unlink(missing_ok=True)
                try:
                    run_ok(["flac", "-8", "--keep-foreign-metadata-if-present", "--silent", "--force", str(p), "-o", str(fo)])
                    sflac = fo.stat().st_size
                except Exception:
                    pass
            row = {
                "path": rel,
                "category": cat,
                "raw_bytes": sz,
                "entropy_bpb": round(byte_entropy(data), 3),
                "7zz_fb273_bytes": s7,
                "zpaq_m5_bytes": szp,
                "prism_dense_bytes": spzm,
                "prism_v7_l22_bytes": sv7,
                "flac8_bytes": sflac,
                "zpaq_minus_7zz": szp - s7,
                "prism_dense_minus_7zz": spzm - s7,
                "prism_v7_minus_7zz": (sv7 - s7) if sv7 is not None else None,
            }
            print(f"ORD {rel:42s} raw={sz:>9,} 7z={s7:>9,} zpaq={szp:>9,} (Δ={szp-s7:>+8,}) v7={sv7 or -1:>9,} pzm={spzm:>9,}", flush=True)
            return row
        finally:
            shutil.rmtree(wdir, ignore_errors=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        per_file = sorted(ex.map(do_file, enumerate(files)), key=lambda r: r["path"])

    # Full-folder totals & leave-one-category-out marginal contribution for 7zz & zpaq (parallelized)
    def run_subset(paths: List[Path], label: str) -> dict:
        wdir = td / f"w_{label}"
        sd = wdir / "src"
        sd.mkdir(parents=True, exist_ok=True)
        try:
            for p in paths:
                rel = p.relative_to(root)
                dst = sd / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.link(p, dst)
            a7 = wdir / "out.7z"
            az = wdir / "out.zpaq"
            ap = wdir / "out.pzm"
            run_ok(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-mfb=273", "-mqs=on", "-ms=on", str(a7), "."], cwd=sd)
            run_ok(["zpaq", "a", str(az), ".", "-m5", "-threads", "2"], cwd=sd)
            run_ok([str(PRISM_BIN), "pack", str(sd), str(ap), "--profile", "dense"])
            return {"7zz": a7.stat().st_size, "zpaq": az.stat().st_size, "prism_dense": ap.stat().st_size}
        finally:
            shutil.rmtree(wdir, ignore_errors=True)

    full = run_subset(files, "ord_full")
    all_set_map = {cat: set(cfiles) for cat, cfiles in by_cat.items()}

    def do_cat(cat: str):
        cfiles = by_cat[cat]
        raw_sum = sum(p.stat().st_size for p in cfiles)
        s_alone = run_subset(cfiles, f"only_{cat}")
        others = [p for p in files if p not in all_set_map[cat]]
        s_without = run_subset(others, f"wo_{cat}")
        m7 = full["7zz"] - s_without["7zz"]
        mz = full["zpaq"] - s_without["zpaq"]
        mp = full["prism_dense"] - s_without["prism_dense"]
        cat_rows = [r for r in per_file if r["category"] == cat]
        flac_sum = sum(r["flac8_bytes"] for r in cat_rows if r["flac8_bytes"] is not None) if cat == "audio_wav" else None
        print(f"CAT {cat:18s} raw={raw_sum:>9,} m7z={m7:>9,} mzpaq={mz:>9,} (Δ={mz-m7:>+8,}) mpzm={mp:>9,}", flush=True)
        return cat, {
            "files": len(cfiles),
            "raw_bytes": raw_sum,
            "sum_single_7zz": sum(r["7zz_fb273_bytes"] for r in cat_rows),
            "sum_single_zpaq": sum(r["zpaq_m5_bytes"] for r in cat_rows),
            "solid_alone_7zz": s_alone["7zz"],
            "solid_alone_zpaq": s_alone["zpaq"],
            "solid_alone_prism_dense": s_alone["prism_dense"],
            "marginal_in_full_7zz": m7,
            "marginal_in_full_zpaq": mz,
            "marginal_in_full_prism_dense": mp,
            "marginal_zpaq_minus_7zz": mz - m7,
            "marginal_prism_minus_7zz": mp - m7,
            "flac8_sum": flac_sum,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        cat_summary = dict(sorted(ex.map(do_cat, sorted(by_cat.keys()))))

    return {"full_solid": full, "categories": cat_summary, "per_file": per_file}


def analyze_already_compressed(td: Path) -> dict:
    root = STARTER / "already_compressed"
    files = sorted(p for p in root.rglob("*") if p.is_file())

    def do_ac(idx_p):
        idx, p = idx_p
        wdir = td / f"ac_{idx}"
        wdir.mkdir(parents=True, exist_ok=True)
        try:
            rel = p.relative_to(root).as_posix()
            cat = ac_category(rel)
            data = p.read_bytes()
            sz = len(data)
            s7 = compress_7z_single(p, wdir)
            szp = compress_zpaq_single(p, wdir)
            spzm = compress_prism_pack(p, wdir, "dense")

            p1 = wdir / "e1.pfl"; p22 = wdir / "e22.pfl"
            pf1 = sz; pf22 = sz
            try:
                run_ok([str(PREFLATE_WRAP), "encode", str(p), str(p1), "1", "4096"])
                chk = wdir / "chk1"; run_ok([str(PREFLATE_WRAP), "decode", str(p1), str(chk)])
                if chk.read_bytes() == data:
                    pf1 = p1.stat().st_size
                chk.unlink(missing_ok=True)
            except Exception:
                pass
            try:
                run_ok([str(PREFLATE_WRAP), "encode", str(p), str(p22), "22", "4096"])
                chk = wdir / "chk22"; run_ok([str(PREFLATE_WRAP), "decode", str(p22), str(chk)])
                if chk.read_bytes() == data:
                    pf22 = p22.stat().st_size
                chk.unlink(missing_ok=True)
            except Exception:
                pass

            pc7 = s7
            pcf = wdir / "e.pcf"; pcz = wdir / "e.pcf.7z"
            try:
                run_ok(["precomp", "-cn", "-o" + str(pcf), str(p)], timeout=180)
                if pcf.exists() and pcf.stat().st_size > 0:
                    run_ok(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-mfb=273", str(pcz), str(pcf)])
                    pc7 = pcz.stat().st_size
            except Exception:
                pass

            sjxl = None
            if p.suffix.lower() in (".jpg", ".jpeg"):
                jo = wdir / "e.jxl"; bo = wdir / "b.jpg"
                try:
                    run_ok(["cjxl", str(p), str(jo), "--lossless_jpeg=1", "-e", "7"])
                    run_ok(["djxl", str(jo), str(bo)])
                    if bo.read_bytes() == data:
                        sjxl = jo.stat().st_size
                except Exception:
                    pass

            best_spec = min(x for x in [sz, s7, pf22, pc7, sjxl] if x is not None)
            print(f"AC  {rel:44s} raw={sz:>9,} 7z={s7:>9,} pzm={spzm:>9,} pfl22={pf22:>9,} pc7={pc7:>9,} jxl={sjxl or -1:>9,}", flush=True)
            return {
                "path": rel,
                "category": cat,
                "raw_bytes": sz,
                "entropy_bpb": round(byte_entropy(data), 3),
                "7zz_fb273_bytes": s7,
                "zpaq_m5_bytes": szp,
                "prism_dense_bytes": spzm,
                "preflate_z1_bytes": pf1,
                "preflate_z22_bytes": pf22,
                "precomp_7zz_fb273_bytes": pc7,
                "cjxl_bytes": sjxl,
                "best_specialist_bytes": best_spec,
                "prism_minus_best_spec": spzm - best_spec,
                "precomp_minus_7zz": pc7 - s7,
            }
        finally:
            shutil.rmtree(wdir, ignore_errors=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        per_file = sorted(ex.map(do_ac, enumerate(files)), key=lambda r: r["path"])

    by_cat: Dict[str, dict] = collections.defaultdict(lambda: {
        "files": 0, "raw_bytes": 0, "7zz_fb273": 0, "zpaq_m5": 0,
        "prism_dense": 0, "preflate_z1": 0, "preflate_z22": 0,
        "precomp_7zz": 0, "cjxl": 0, "best_specialist": 0,
    })
    for r in per_file:
        c = by_cat[r["category"]]
        c["files"] += 1
        c["raw_bytes"] += r["raw_bytes"]
        c["7zz_fb273"] += r["7zz_fb273_bytes"]
        c["zpaq_m5"] += r["zpaq_m5_bytes"]
        c["prism_dense"] += r["prism_dense_bytes"]
        c["preflate_z1"] += min(r["preflate_z1_bytes"], r["raw_bytes"])
        c["preflate_z22"] += min(r["preflate_z22_bytes"], r["raw_bytes"])
        c["precomp_7zz"] += min(r["precomp_7zz_fb273_bytes"], r["7zz_fb273_bytes"])
        c["cjxl"] += (r["cjxl_bytes"] if r["cjxl_bytes"] is not None else min(r["precomp_7zz_fb273_bytes"], r["7zz_fb273_bytes"]))
        c["best_specialist"] += r["best_specialist_bytes"]

    return {"categories": dict(sorted(by_cat.items())), "per_file": per_file}


def main() -> int:
    td = Path(tempfile.mkdtemp(prefix="gap_analysis_"))
    try:
        ord_res = analyze_ordinary(td)
        ac_res = analyze_already_compressed(td)
        out = {
            "schema_version": 1,
            "generated_utc": "2026-12-21",
            "note": "Per-file and leave-one-category-out byte-gap decomposition on starter_v1 (sizes only; not locked headline timings).",
            "ordinary_folder": ord_res,
            "already_compressed": ac_res,
        }
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {OUT_JSON}")
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
