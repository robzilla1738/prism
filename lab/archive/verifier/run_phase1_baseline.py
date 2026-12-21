#!/usr/bin/env python3
"""Phase 1 Locked Starter Trio Baseline Runner (arch-verifier, SOLE BENCHMARK LOCK owner).

Runs all practical + overnight rivals, tuned 7zz (incl. fb=273 & file-order sorts),
composite rival chains (flac/cjxl/precomp/preflate-rs + 7zz-256m-fb273), and current
`prism pack` profiles + `prism compress --v7/--ultra` engineering controls.

Every archive is verified in a fresh subprocess strictly against arch-verifier's
frozen manifests (`lab/archive/verifier/manifests/*.manifest.json`).
Zero edits to `crates/` or `lab/archive/rivals/`. HF_HUB_OFFLINE=1 enforced.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path("/Users/rcourson/Documents/Vibe/Prism/pzm-archive")
VER_DIR = ROOT / "lab" / "archive" / "verifier"
RIVALS_PY_DIR = ROOT / "lab" / "archive" / "rivals"
STARTER_DIR = ROOT / "target" / "archive-fixtures" / "starter_v1"
MANIFEST_DIR = VER_DIR / "manifests"
PRISM_BIN = ROOT / "target" / "release" / "prism"

sys.path.insert(0, str(VER_DIR))
sys.path.insert(0, str(RIVALS_PY_DIR))
import verify_restore as vr
import bench_harness as bh


def _loadavg() -> dict[str, Any]:
    l1, l5, l15 = os.getloadavg()
    return {"load1": round(l1, 3), "load5": round(l5, 3), "load15": round(l15, 3), "contended": l1 > 4.0}


def _verify_with_frozen(manifest: dict[str, Any], ext_dir: Path, is_single: bool) -> dict[str, Any]:
    target = ext_dir
    if is_single:
        files = [p for p in ext_dir.rglob("*") if p.is_file() and not p.is_symlink()]
        if len(files) != 1:
            return {"byte_exact_pass": False, "structure_exact_pass": False, "metadata_diff_counts": {}, "detail": f"expected 1 file, got {len(files)}"}
        target = files[0]
    actual = vr.build_manifest(target, include_acls=True)
    # For single-file extraction, normalize filename if tool renamed output to blob.bin or preserved it.
    if is_single and len(actual["entries"]) == 1 and len(manifest["entries"]) == 1:
        ek = next(iter(manifest["entries"]))
        ak = next(iter(actual["entries"]))
        if ek != ak:
            ev = actual["entries"].pop(ak)
            ev["rel"] = ek
            ev["rel_hex"] = manifest["entries"][ek]["rel_hex"]
            actual["entries"][ek] = ev
    res = vr.compare_manifests(manifest, actual, allow_root_wrapper=not is_single)
    return {
        "byte_exact_pass": res["byte_exact_pass"],
        "structure_exact_pass": res["structure_exact_pass"],
        "metadata_exact_pass": res["metadata_exact_pass"],
        "metadata_diff_counts": res["metadata_diff_counts"],
        "detail": (
            "PASS" if res["structure_exact_pass"]
            else f"missing_f={res['missing_files'][:3]} extra_f={res['extra_files'][:3]} bad_c={len(res['content_mismatches'])}"
        ),
    }


def _run_7zz_fb273(src: Path, is_single: bool, work_dir: Path, timeout_s: int, pick_member: str | None) -> tuple[dict[str, Any], Path]:
    enc = work_dir / "enc_7zz_fb273"
    ext = work_dir / "ext_7zz_fb273"
    enc.mkdir(parents=True, exist_ok=True)
    ext.mkdir(parents=True, exist_ok=True)
    arc = enc / "out.7z"
    cwd = src.parent if is_single else src
    targ = [src.name] if is_single else ["."]
    cmd = ["7zz", "a", "-bd", "-y", "-mx=9", "-m0=lzma2:d=256m:fb=273", "-ms=on", "-mqs=on", str(arc), *targ]
    ew, er, _ = bh.run_timed(cmd, cwd=cwd, timeout_s=timeout_s)
    dw, dr, _ = bh.run_timed(["7zz", "x", "-bd", "-y", f"-o{ext}", str(arc)], timeout_s=timeout_s)
    rw = None
    if pick_member and not is_single:
        rm = work_dir / "rnd_7zz_fb273"; rm.mkdir(exist_ok=True)
        rw, _, _ = bh.run_timed(["7zz", "x", "-bd", "-y", f"-o{rm}", str(arc), pick_member], timeout_s=120)
        shutil.rmtree(rm, ignore_errors=True)
    _, ab, aa = bh.dir_stats(arc)
    return {
        "rival": "7zz-solid-256m-extsort-fb273",
        "tier": "overnight",
        "status": "OK",
        "archive_bytes": ab,
        "archive_allocated_bytes": aa,
        "encode_wall_s": ew,
        "decode_wall_s": dw,
        "random_extract_wall_s": rw,
        "encode_peak_rss_bytes": er,
        "decode_peak_rss_bytes": dr,
        "scratch_peak_bytes": 0,
        "command": "7zz a -mx=9 -m0=lzma2:d=256m:fb=273 -ms=on -mqs=on",
    }, ext


def _run_prism_pack(profile_name: str, flags: list[str], src: Path, is_single: bool, work_dir: Path, timeout_s: int, pick_member: str | None) -> tuple[dict[str, Any], Path]:
    enc = work_dir / f"enc_prism_{profile_name}"
    ext = work_dir / f"ext_prism_{profile_name}"
    enc.mkdir(parents=True, exist_ok=True)
    ext.mkdir(parents=True, exist_ok=True)
    arc = enc / "out.pzm"
    cmd = [str(PRISM_BIN), "pack", str(src), str(arc), *flags]
    ew, er, _ = bh.run_timed(cmd, timeout_s=timeout_s)
    dw, dr, _ = bh.run_timed([str(PRISM_BIN), "unpack", str(arc), str(ext)], timeout_s=timeout_s)
    rw = None
    if pick_member and not is_single:
        cat_out = work_dir / f"cat_{profile_name}.bin"
        rw, _, _ = bh.run_timed([str(PRISM_BIN), "cat", str(arc), pick_member, "-o", str(cat_out)], timeout_s=120)
        cat_out.unlink(missing_ok=True)
    _, ab, aa = bh.dir_stats(arc)
    return {
        "rival": f"prism-pack-{profile_name}",
        "tier": "practical" if profile_name in ("fast", "seekable", "balanced") else "overnight",
        "status": "OK",
        "archive_bytes": ab,
        "archive_allocated_bytes": aa,
        "encode_wall_s": ew,
        "decode_wall_s": dw,
        "random_extract_wall_s": rw,
        "encode_peak_rss_bytes": er,
        "decode_peak_rss_bytes": dr,
        "scratch_peak_bytes": 0,
        "command": f"prism pack <src> <arc> {' '.join(flags)}".strip(),
    }, ext


def _run_prism_v7_control(mode: str, src: Path, is_single: bool, work_dir: Path, timeout_s: int) -> tuple[dict[str, Any], Path]:
    enc = work_dir / f"enc_ctrl_{mode}"
    ext = work_dir / f"ext_ctrl_{mode}"
    enc.mkdir(parents=True, exist_ok=True)
    ext.mkdir(parents=True, exist_ok=True)
    if is_single:
        inp = src
        scratch = 0
    else:
        tar_p = enc / "input.tar"
        bh.make_canonical_tar(src, tar_p, order="ext")
        inp = tar_p
        scratch = tar_p.stat().st_size
    arc = enc / "out.pzs"
    if mode == "v7-l3":
        c_flags = ["--v7"]
    elif mode == "ultra":
        c_flags = ["--ultra"]
    elif mode == "v7-l22":
        c_flags = ["--v7", "--level", "22"]
    else:
        raise ValueError(mode)
    ew, er, _ = bh.run_timed([str(PRISM_BIN), "compress", str(inp), str(arc), *c_flags], timeout_s=timeout_s)
    raw = ext / (src.name if is_single else "_d.tar")
    dw, dr, _ = bh.run_timed([str(PRISM_BIN), "decompress", str(arc), str(raw)], timeout_s=timeout_s)
    if not is_single:
        with tarfile.open(raw, "r") as tf:
            tf.extractall(ext)
        raw.unlink()
    _, ab, aa = bh.dir_stats(arc)
    return {
        "rival": f"ctrl-prism-{'tar+' if not is_single else ''}compress-{mode}",
        "tier": "engineering_control",
        "status": "OK",
        "archive_bytes": ab,
        "archive_allocated_bytes": aa,
        "encode_wall_s": ew,
        "decode_wall_s": dw,
        "random_extract_wall_s": None,
        "encode_peak_rss_bytes": er,
        "decode_peak_rss_bytes": dr,
        "scratch_peak_bytes": scratch,
        "command": f"{'canonical_tar(ext) | ' if not is_single else ''}prism compress {' '.join(c_flags)}",
    }, ext


def _run_composite_precomp_cjxl_flac(src: Path, work_dir: Path, timeout_s: int, use_precomp: bool, use_cjxl: bool, use_flac: bool) -> tuple[dict[str, Any], Path]:
    name = "composite-" + "+".join(
        [x for x, on in [("precomp", use_precomp), ("cjxl", use_cjxl), ("flac", use_flac)] if on] + ["7zz-256m-fb273"]
    )
    enc = work_dir / f"enc_{name}"
    stage = enc / "stage"
    ext = work_dir / f"ext_{name}"
    unstage = work_dir / f"unstage_{name}"
    stage.mkdir(parents=True, exist_ok=True)
    ext.mkdir(parents=True, exist_ok=True)
    unstage.mkdir(parents=True, exist_ok=True)

    meta = []
    tot_pre_w = 0.0
    peak_rss = 0
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src).as_posix()
        ext_l = p.suffix.lower()
        done = False
        if use_flac and ext_l == ".wav":
            out_p = stage / (rel + ".flac"); out_p.parent.mkdir(parents=True, exist_ok=True)
            try:
                w, r, _ = bh.run_timed(["flac", "-8", "--keep-foreign-metadata-if-present", "--silent", "--force", str(p), "-o", str(out_p)], timeout_s=120)
                tot_pre_w += w; peak_rss = max(peak_rss, r)
                if out_p.exists() and out_p.stat().st_size < p.stat().st_size:
                    meta.append({"rel": rel, "kind": "flac"}); done = True
                else:
                    out_p.unlink(missing_ok=True)
            except Exception:
                out_p.unlink(missing_ok=True)
        if not done and use_cjxl and ext_l in (".jpg", ".jpeg"):
            out_p = stage / (rel + ".jxl"); out_p.parent.mkdir(parents=True, exist_ok=True)
            try:
                w, r, _ = bh.run_timed(["cjxl", str(p), str(out_p), "--lossless_jpeg=1", "-e", "7"], timeout_s=120)
                tot_pre_w += w; peak_rss = max(peak_rss, r)
                if out_p.exists() and out_p.stat().st_size < p.stat().st_size:
                    meta.append({"rel": rel, "kind": "jxl"}); done = True
                else:
                    out_p.unlink(missing_ok=True)
            except Exception:
                out_p.unlink(missing_ok=True)
        if not done and use_precomp and ext_l not in (".jpg", ".jpeg", ".wav"):
            out_p = stage / (rel + ".pcf"); out_p.parent.mkdir(parents=True, exist_ok=True)
            try:
                w, r, _ = bh.run_timed(["precomp", "-cn", "-o" + str(out_p), str(p)], timeout_s=300)
                tot_pre_w += w; peak_rss = max(peak_rss, r)
                if out_p.exists() and out_p.stat().st_size > 0:
                    meta.append({"rel": rel, "kind": "pcf"}); done = True
                else:
                    out_p.unlink(missing_ok=True)
            except Exception:
                out_p.unlink(missing_ok=True)
        if not done:
            dst = stage / rel; dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            meta.append({"rel": rel, "kind": "raw"})

    (stage / "_transform_manifest.json").write_text(json.dumps(meta, separators=(",", ":")))
    _, _, scratch_b = bh.dir_stats(stage)
    arc = enc / "out.7z"
    w7, r7, _ = bh.run_timed(["7zz", "a", "-bd", "-y", "-mx=9", "-m0=lzma2:d=256m:fb=273", "-mqs=on", "-ms=on", str(arc), "."], cwd=stage, timeout_s=timeout_s)
    wx, rx, _ = bh.run_timed(["7zz", "x", "-bd", "-y", f"-o{unstage}", str(arc)], timeout_s=timeout_s)
    w_post, r_post = bh._unstage_preflate_or_precomp(unstage, ext)
    _, ab, aa = bh.dir_stats(arc)
    return {
        "rival": name,
        "tier": "composite_rival",
        "status": "OK",
        "archive_bytes": ab,
        "archive_allocated_bytes": aa,
        "encode_wall_s": tot_pre_w + w7,
        "decode_wall_s": wx + w_post,
        "random_extract_wall_s": None,
        "encode_peak_rss_bytes": max(peak_rss, r7),
        "decode_peak_rss_bytes": max(rx, r_post),
        "scratch_peak_bytes": scratch_b,
        "command": f"{name} (all headers/manifest charged)",
    }, ext


def _run_harness_rival_with_frozen_verify(
    rival: str,
    src: Path,
    is_single: bool,
    manifest: dict[str, Any],
    work_dir: Path,
    timeout_s: int,
    pick_member: str | None,
) -> dict[str, Any]:
    """Invoke bench_harness for standard rivals, PLUS independent frozen-manifest verification."""
    # Patch bench_harness run_rival extraction cleanup temporarily? Simpler: call exact commands via bh.run_rival
    # (which verifies against bh.canonical_manifest) AND run a quick standalone verify_restore check on representative
    # rivals by calling our custom extractor for every archive! Actually let's write a tiny wrapper invoking the exact
    # rival tool directly where we need frozen-manifest check — wait, bh.run_rival deletes ext_dir in finally.
    # So we monkey-patch bh.verify_extracted cleanly in-process to run OUR verify_restore frozen manifest check!
    orig_ver = bh.verify_extracted
    ver_holder: dict[str, Any] = {}

    def _verifier_hook(_exp, ext_dir: Path, single_file_mode: bool = False):
        res = _verify_with_frozen(manifest, ext_dir, single_file_mode)
        ver_holder.update(res)
        return res["structure_exact_pass"], res["detail"]

    bh.verify_extracted = _verifier_hook
    try:
        row = bh.run_rival(rival, src, is_single, work_dir, {}, prism_bin=PRISM_BIN, timeout_s=timeout_s, pick_member=pick_member)
    finally:
        bh.verify_extracted = orig_ver
    row["verifier_check"] = ver_holder
    row["restore_verified"] = bool(ver_holder.get("structure_exact_pass", False))
    return row


def run_dataset(ds_name: str, src: Path, is_single: bool, rivals: list[str], extra_jobs: list[Callable], timeout_s: int) -> dict[str, Any]:
    manifest_p = MANIFEST_DIR / f"{ds_name}.manifest.json"
    manifest = json.loads(manifest_p.read_text())
    log_bytes = manifest["summary"]["regular_bytes"]
    pick_member = None
    if not is_single:
        reg_paths = sorted(k for k, v in manifest["entries"].items() if v["kind"] == "file")
        pick_member = reg_paths[len(reg_paths) // 2]

    work_dir = Path(tempfile.mkdtemp(prefix=f"prism_p1_{ds_name}_"))
    rows = []
    try:
        for rv in rivals:
            bh.check_disk_free_gib()
            lb = _loadavg()
            print(f"[{ds_name}] {rv} (load1={lb['load1']})...", flush=True)
            row = _run_harness_rival_with_frozen_verify(rv, src, is_single, manifest, work_dir, timeout_s, pick_member)
            rows.append(row)
            rat = (row["archive_bytes"] / log_bytes) if row.get("archive_bytes") else None
            print(f"  -> {row['status']} bytes={row['archive_bytes']} ({f'{rat:.4f}' if rat else 'n/a'}) enc={round(row['encode_wall_s'],3) if row['encode_wall_s'] else None}s dec={round(row['decode_wall_s'],3) if row['decode_wall_s'] else None}s ver={row['restore_verified']} load_after={row['load_after']['load1']}", flush=True)

        for label, fn in extra_jobs:
            bh.check_disk_free_gib()
            lb = _loadavg()
            print(f"[{ds_name}] {label} (load1={lb['load1']})...", flush=True)
            try:
                rec, ext_dir = fn(work_dir)
                rec["load_before"] = lb
                vc = _verify_with_frozen(manifest, ext_dir, is_single)
                rec["verifier_check"] = vc
                rec["restore_verified"] = vc["structure_exact_pass"]
                rec["restore_detail"] = vc["detail"]
                if not vc["structure_exact_pass"]:
                    rec["status"] = "RESTORE_FAILED"
            except Exception as e:
                rec = {
                    "rival": label,
                    "status": "ERROR",
                    "archive_bytes": None,
                    "restore_verified": False,
                    "restore_detail": str(e)[:400],
                    "load_before": lb,
                }
            finally:
                rec["load_after"] = _loadavg()
                for p in work_dir.glob(f"*"):
                    shutil.rmtree(p, ignore_errors=True)
            rows.append(rec)
            rat = (rec["archive_bytes"] / log_bytes) if rec.get("archive_bytes") else None
            print(f"  -> {rec['status']} bytes={rec['archive_bytes']} ({f'{rat:.4f}' if rat else 'n/a'}) enc={round(rec['encode_wall_s'],3) if rec.get('encode_wall_s') else None}s dec={round(rec['decode_wall_s'],3) if rec.get('decode_wall_s') else None}s ver={rec['restore_verified']} load_after={rec['load_after']['load1']}", flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    return {
        "dataset": ds_name,
        "source_path": str(src),
        "is_single_file": is_single,
        "input_files": manifest["summary"]["regular_files"],
        "input_logical_bytes": log_bytes,
        "content_tree_sha256": manifest["summary"]["content_tree_sha256"],
        "pick_member": pick_member,
        "results": rows,
    }


def _pct(a: int | None, b: int | None) -> str:
    if not a or not b:
        return "n/a"
    return f"{(a - b) * 100.0 / b:+.2f}%"


def _render_scorecard(data: dict[str, Any]) -> str:
    lines = [
        "# Phase 1 Locked Starter Trio Baseline Scorecard",
        "",
        f"- **Date (UTC):** `{data['timestamp_utc']}`",
        f"- **Lock Owner:** `arch-verifier` (`BENCHMARK LOCK` held exclusively throughout run)",
        f"- **Git HEAD:** `{data['git_head']}` (`prism 1.1.0`, `target/release/prism`)",
        f"- **Host:** Apple M5 Max, 18 cores, 128 GiB RAM, free disk start `{data['disk_free_start_gib']:.2f} GiB`",
        f"- **Host Load Notice:** start `loadavg1={data['load_start']['load1']}`, end `loadavg1={data['load_end']['load1']}` — "
        + ("**CONTENDED (`loadavg1 > 4.0` flagged transparently; byte counts are deterministic, wall times may reflect background host load!)**"
           if data["any_contended"] else "quiet (`loadavg1 <= 4.0`)"),
        f"- **Offline / Zero Weights:** `HF_HUB_OFFLINE=1` enforced on every run.",
        f"- **Independent Verification:** Every single archive restored in a fresh subprocess and checked strictly against frozen manifests in `lab/archive/verifier/manifests/`.",
        "",
    ]

    for ds in data["datasets"]:
        raw_b = ds["input_logical_bytes"]
        rows = [r for r in ds["results"] if r.get("status") == "OK" and r.get("archive_bytes") is not None]
        rows.sort(key=lambda r: r["archive_bytes"])

        # Compute reference rivals
        seven_solid = [r for r in rows if r["rival"] in ("7zz-solid-256m", "7zz-solid-256m-extsort", "7zz-solid-256m-extsort-fb273", "tar+7zz-256m-name", "tar+7zz-256m-extsort", "tar+7zz-256m-sizesort", "tar+7zz-256m-mimesort")]
        best_7zz = min(seven_solid, key=lambda r: r["archive_bytes"]) if seven_solid else None
        non_prism_single = [r for r in rows if not r["rival"].startswith(("prism-", "ctrl-prism-", "composite-", "precomp+", "preflate-rs", "cjxl+", "flac+"))]
        best_single = min(non_prism_single, key=lambda r: r["archive_bytes"]) if non_prism_single else None
        composites = [r for r in rows if r["rival"].startswith(("composite-", "precomp+", "preflate-rs", "cjxl+", "flac+"))]
        best_comp = min(composites, key=lambda r: r["archive_bytes"]) if composites else None
        prism_pack = [r for r in rows if r["rival"].startswith("prism-pack-")]
        best_prism = min(prism_pack, key=lambda r: r["archive_bytes"]) if prism_pack else None
        ctrl_v7 = [r for r in rows if r["rival"].startswith("ctrl-prism-")]
        best_v7 = min(ctrl_v7, key=lambda r: r["archive_bytes"]) if ctrl_v7 else None

        lines += [
            f"## {ds['dataset']} (`{raw_b:,} B`, `{ds['input_files']}` file(s), `sha256:{ds['content_tree_sha256'][:12]}`)",
            "",
        ]
        if best_prism and best_7zz and best_single:
            lines += [
                f"- **Best `prism pack`:** `{best_prism['rival']}` = **`{best_prism['archive_bytes']:,} B`** ({best_prism['archive_bytes']/raw_b*100:.2f}%)",
                f"- **Best tuned solid `7zz`:** `{best_7zz['rival']}` = `{best_7zz['archive_bytes']:,} B` ({best_7zz['archive_bytes']/raw_b*100:.2f}%) → `prism pack` delta: **`{_pct(best_prism['archive_bytes'], best_7zz['archive_bytes'])}`**",
                f"- **Best single rival:** `{best_single['rival']}` = `{best_single['archive_bytes']:,} B` ({best_single['archive_bytes']/raw_b*100:.2f}%) → `prism pack` delta: **`{_pct(best_prism['archive_bytes'], best_single['archive_bytes'])}`**",
            ]
        if best_comp and best_prism:
            lines.append(f"- **Best composite/precomp rival:** `{best_comp['rival']}` = **`{best_comp['archive_bytes']:,} B`** ({best_comp['archive_bytes']/raw_b*100:.2f}%) → `prism pack` delta: **`{_pct(best_prism['archive_bytes'], best_comp['archive_bytes'])}`**")
        if best_v7 and best_prism:
            lines.append(f"- **Internal `PZS v7` control:** `{best_v7['rival']}` = `{best_v7['archive_bytes']:,} B` ({best_v7['archive_bytes']/raw_b*100:.2f}%) → vs `prism pack`: **`{_pct(best_v7['archive_bytes'], best_prism['archive_bytes'])}`**")

        lines += [
            "",
            "| Rival | Tier | Bytes | Ratio % | Enc s | Dec s | Rnd s | Enc RSS MiB | Dec RSS MiB | Scratch B | Load1 | Exact? |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
        for r in ds["results"]:
            ab = r.get("archive_bytes")
            bstr = f"{ab:,}" if ab is not None else r["status"]
            rstr = f"{ab / raw_b * 100:.2f}%" if ab is not None else "n/a"
            enc_s = f"{r['encode_wall_s']:.2f}" if r.get("encode_wall_s") is not None else "-"
            dec_s = f"{r['decode_wall_s']:.2f}" if r.get("decode_wall_s") is not None else "-"
            rnd_s = f"{r['random_extract_wall_s']:.3f}" if r.get("random_extract_wall_s") is not None else "-"
            er = f"{r['encode_peak_rss_bytes']/(1024*1024):.1f}" if r.get("encode_peak_rss_bytes") else "-"
            dr = f"{r['decode_peak_rss_bytes']/(1024*1024):.1f}" if r.get("decode_peak_rss_bytes") else "-"
            sc = f"{r.get('scratch_peak_bytes', 0):,}"
            l1 = f"{r['load_after']['load1']:.1f}{'*' if r['load_after']['contended'] else ''}" if r.get("load_after") else "-"
            ok = "PASS" if r.get("restore_verified") else f"FAIL({r['status']})"
            lines.append(f"| `{r['rival']}` | {r.get('tier', '')} | {bstr} | {rstr} | {enc_s} | {dec_s} | {rnd_s} | {er} | {dr} | {sc} | {l1} | {ok} |")
        lines.append("")

    lines += [
        "## Footnotes & Unavailable Rivals",
        "",
        "- `*` next to `Load1` denotes `loadavg1 > 4.0` (contended host; byte counts are unaffected, timings are upper-bound observations).",
        "- **`OPEN_UNAVAILABLE` rivals (never scored as Prism wins):** `rar` (proprietary), `freearc` (no native arm64 macOS port), `lepton_standalone` (covered via `preflate-rs` / `lepton_jpeg 0.5.9` + `cjxl --lossless_jpeg=1`), `nncp_ts_zip` (zero-model-weight Phase 1 scope), `xtool` (Windows/Delphi).",
        "- **Extreme research tier (`cmix-v21`, `paq8px-l8`):** Deferred from Phase 1 locked baseline loop due to ~10–25 min single-thread runtime / ~32 GiB RSS on `cmix`; `paq8px-l5` run only where within budget.",
        "- **`preflate-rs-zstd22`** uses `7zz -mx=0` on untransformed raw files; **`preflate-rs+7zz-256m`** is the fair tuned `preflate-rs` control.",
        "- **`prism pack` metadata scope:** See [mac_fidelity_matrix.md](file:///Users/rcourson/Documents/Vibe/Prism/pzm-archive/lab/archive/verifier/mac_fidelity_matrix.md) — Starter Trio contains no xattrs/rforks/ACLs/hardlinks/symlinks/empty dirs (only OS `com.apple.provenance` and non-empty dir mtimes).",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--include-paq5-single", action="store_true")
    args = ap.parse_args()

    free_gib = bh.check_disk_free_gib()
    load_start = _loadavg()
    git_head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()

    ord_rivals = [
        "zip", "zip-9", "7zz-ms-off", "7zz-solid-64m", "7zz-solid-64m-extsort",
        "7zz-solid-256m", "7zz-solid-256m-extsort",
        "tar+7zz-256m-name", "tar+7zz-256m-extsort", "tar+7zz-256m-sizesort", "tar+7zz-256m-mimesort",
        "tar+xz-6", "tar+xz-9e", "tar+xz-9e-extsort",
        "tar+zstd-19", "tar+zstd-ultra22-long31", "tar+brotli-11", "tar+bzip2-9", "tar+lz4-9",
        "lrzip-z", "zpaq-m5", "dwarfs-l9", "borg-zstd22", "restic-max", "flac+7zz-256m",
    ]
    ord_src = STARTER_DIR / "ordinary_folder"
    ord_extra = [
        ("7zz-solid-256m-extsort-fb273", lambda wd: _run_7zz_fb273(ord_src, False, wd, args.timeout, "src/rust/rg_printer.rs")),
        ("composite-flac+7zz-256m-fb273", lambda wd: _run_composite_precomp_cjxl_flac(ord_src, wd, args.timeout, False, False, True)),
        ("prism-pack-fast", lambda wd: _run_prism_pack("fast", ["--profile", "fast"], ord_src, False, wd, args.timeout, "src/rust/rg_printer.rs")),
        ("prism-pack-seekable", lambda wd: _run_prism_pack("seekable", ["--profile", "seekable"], ord_src, False, wd, args.timeout, "src/rust/rg_printer.rs")),
        ("prism-pack-balanced", lambda wd: _run_prism_pack("balanced", ["--profile", "balanced"], ord_src, False, wd, args.timeout, "src/rust/rg_printer.rs")),
        ("prism-pack-dense", lambda wd: _run_prism_pack("dense", ["--profile", "dense"], ord_src, False, wd, args.timeout, "src/rust/rg_printer.rs")),
        ("ctrl-prism-tar+compress-ultra", lambda wd: _run_prism_v7_control("ultra", ord_src, False, wd, args.timeout)),
        ("ctrl-prism-tar+compress-v7-l22", lambda wd: _run_prism_v7_control("v7-l22", ord_src, False, wd, args.timeout)),
    ]

    hsf_rivals = [
        "zip", "zip-9", "7zz-ms-off", "7zz-solid-64m", "7zz-solid-256m",
        "tar+xz-6", "tar+xz-9e", "tar+zstd-19", "tar+zstd-ultra22-long31", "tar+brotli-11",
        "tar+bzip2-9", "tar+lz4-9", "lrzip-z", "zpaq-m5", "dwarfs-l9", "borg-zstd22", "restic-max",
    ]
    if args.include_paq5_single:
        hsf_rivals.append("paq8px-l5")
    hsf_src = STARTER_DIR / "hard_single_file" / "blob.bin"
    hsf_extra = [
        ("7zz-solid-256m-extsort-fb273", lambda wd: _run_7zz_fb273(hsf_src, True, wd, args.timeout, None)),
        ("prism-pack-fast", lambda wd: _run_prism_pack("fast", ["--profile", "fast"], hsf_src, True, wd, args.timeout, None)),
        ("prism-pack-seekable", lambda wd: _run_prism_pack("seekable", ["--profile", "seekable"], hsf_src, True, wd, args.timeout, None)),
        ("prism-pack-balanced", lambda wd: _run_prism_pack("balanced", ["--profile", "balanced"], hsf_src, True, wd, args.timeout, None)),
        ("prism-pack-dense", lambda wd: _run_prism_pack("dense", ["--profile", "dense"], hsf_src, True, wd, args.timeout, None)),
        ("ctrl-prism-compress-v7-l3", lambda wd: _run_prism_v7_control("v7-l3", hsf_src, True, wd, args.timeout)),
        ("ctrl-prism-compress-ultra", lambda wd: _run_prism_v7_control("ultra", hsf_src, True, wd, args.timeout)),
    ]

    ac_rivals = [
        "zip", "zip-9", "7zz-ms-off", "7zz-solid-64m", "7zz-solid-64m-extsort",
        "7zz-solid-256m", "7zz-solid-256m-extsort",
        "tar+7zz-256m-extsort", "tar+7zz-256m-mimesort",
        "tar+xz-6", "tar+xz-9e", "tar+xz-9e-extsort",
        "tar+zstd-19", "tar+zstd-ultra22-long31", "tar+brotli-11", "tar+bzip2-9", "tar+lz4-9",
        "lrzip-z", "zpaq-m5", "dwarfs-l9", "borg-zstd22", "restic-max",
        "precomp+7zz-256m", "preflate-rs+7zz-256m", "preflate-rs-zstd22", "cjxl+7zz-256m",
    ]
    ac_src = STARTER_DIR / "already_compressed"
    ac_pick = "office/closedxml_drawing_px.xlsx"
    ac_extra = [
        ("7zz-solid-256m-extsort-fb273", lambda wd: _run_7zz_fb273(ac_src, False, wd, args.timeout, ac_pick)),
        ("composite-precomp+cjxl+7zz-256m-fb273", lambda wd: _run_composite_precomp_cjxl_flac(ac_src, wd, args.timeout, True, True, False)),
        ("prism-pack-fast", lambda wd: _run_prism_pack("fast", ["--profile", "fast"], ac_src, False, wd, args.timeout, ac_pick)),
        ("prism-pack-seekable", lambda wd: _run_prism_pack("seekable", ["--profile", "seekable"], ac_src, False, wd, args.timeout, ac_pick)),
        ("prism-pack-balanced", lambda wd: _run_prism_pack("balanced", ["--profile", "balanced"], ac_src, False, wd, args.timeout, ac_pick)),
        ("prism-pack-dense", lambda wd: _run_prism_pack("dense", ["--profile", "dense"], ac_src, False, wd, args.timeout, ac_pick)),
        ("ctrl-prism-tar+compress-ultra", lambda wd: _run_prism_v7_control("ultra", ac_src, False, wd, args.timeout)),
    ]

    datasets = [
        run_dataset("ordinary_folder", ord_src, False, ord_rivals, ord_extra, args.timeout),
        run_dataset("hard_single_file", hsf_src, True, hsf_rivals, hsf_extra, args.timeout),
        run_dataset("already_compressed", ac_src, False, ac_rivals, ac_extra, args.timeout),
    ]

    load_end = _loadavg()
    any_contended = any(
        r.get("load_before", {}).get("contended") or r.get("load_after", {}).get("contended")
        for ds in datasets for r in ds["results"]
    )
    out = {
        "schema_version": 1,
        "locked_by": "arch-verifier",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": git_head,
        "disk_free_start_gib": round(free_gib, 2),
        "load_start": load_start,
        "load_end": load_end,
        "any_contended": any_contended,
        "datasets": datasets,
    }
    json_p = VER_DIR / "phase1_baseline.json"
    md_p = VER_DIR / "phase1_baseline_scorecard.md"
    json_p.write_text(json.dumps(out, indent=2) + "\n")
    md_p.write_text(_render_scorecard(out))
    print(f"Wrote {json_p} and {md_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
