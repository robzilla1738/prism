#!/usr/bin/env python3
"""Multi-scoreboard runner for dev_corpus_v1 (SB1..SB5).

Wraps bench_harness.py for SB1..SB4 and implements SB5 multi-snapshot Vault
history comparisons (prism vault --ultra vs git gc --aggressive, borg -C zstd,22,
restic --compression max, zpaq -m5, and standalone 7zz-solid-256m-fb273).

Every snapshot/archive is verified via fresh-process byte-exact restore.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import bench_harness as bh

PRISM_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism")
DEV_CORPUS = PRISM_ROOT / "pzm-archive" / "target" / "archive-fixtures" / "dev_corpus_v1"
DEFAULT_PRISM_BIN = PRISM_ROOT / "pzm-archive" / "target" / "release" / "prism"


def run_sb5_sequence(seq_name: str, seq_dir: Path, prism_bin: Path, timeout_s: int = 1800) -> dict:
    """Benchmark multi-snapshot dedup/delta across ordered subdirectories."""
    snaps = sorted(p for p in seq_dir.iterdir() if p.is_dir())
    if not snaps:
        raise ValueError(f"No snapshot subdirs in {seq_dir}")
    manifests = {s.name: bh.canonical_manifest(s) for s in snaps}
    total_logical = sum(sum(e["size"] for e in m.values() if e.get("type", "file") == "file") for m in manifests.values())
    total_alloc = sum(bh.dir_stats(s)[2] for s in snaps)

    results = []
    td = Path(tempfile.mkdtemp(prefix=f"sb5_{seq_name}_"))
    try:
        # 1. prism vault --ultra
        def test_prism_vault(mode_flag: str, label: str) -> dict:
            load_b = bh.get_loadavg()
            vdir = td / f"pv_{label}"
            t0 = time.perf_counter()
            rss = 0
            try:
                _, r0, _ = bh.run_timed([str(prism_bin), "vault", "init", str(vdir)], timeout_s=60)
                rss = max(rss, r0)
                snap_ids = []
                for s in snaps:
                    _, r1, _ = bh.run_timed([str(prism_bin), "vault", "snapshot", str(vdir), str(s), mode_flag, "--label", s.name], timeout_s=timeout_s)
                    rss = max(rss, r1)
                enc_w = time.perf_counter() - t0
                # Parse snapshot IDs via list --json
                lst = subprocess.run([str(prism_bin), "vault", "list", str(vdir), "--json"], env=bh.safe_env(), capture_output=True, text=True, check=True)
                data = json.loads(lst.stdout)
                items = data if isinstance(data, list) else data.get("snapshots", [])
                for item in items:
                    snap_ids.append((item.get("label") or item.get("id"), item["id"]))
                _, repo_b, repo_alloc = bh.dir_stats(vdir)
                t1 = time.perf_counter()
                drss = 0
                ok_all = True
                detail = f"{len(snaps)} snaps"
                by_label = {lbl: sid for lbl, sid in snap_ids}
                for s in snaps:
                    sid = by_label.get(s.name)
                    if not sid:
                        ok_all = False; detail = f"missing snap {s.name}"; break
                    out_d = td / f"ext_{label}_{s.name}"
                    _, rd, _ = bh.run_timed([str(prism_bin), "vault", "restore", str(vdir), sid, str(out_d)], timeout_s=timeout_s)
                    drss = max(drss, rd)
                    ok, det = bh.verify_extracted(manifests[s.name], out_d)
                    shutil.rmtree(out_d, ignore_errors=True)
                    if not ok:
                        ok_all = False; detail = f"{s.name}: {det}"; break
                dec_w = time.perf_counter() - t1
                return {"rival": f"prism-vault-{label}", "status": "OK" if ok_all else "RESTORE_FAILED",
                        "archive_bytes": repo_b, "archive_allocated_bytes": repo_alloc,
                        "encode_wall_s": enc_w, "decode_wall_s": dec_w,
                        "encode_peak_rss_bytes": rss, "decode_peak_rss_bytes": drss,
                        "restore_verified": ok_all, "restore_detail": detail,
                        "load_before": load_b, "load_after": bh.get_loadavg()}
            except Exception as e:
                return {"rival": f"prism-vault-{label}", "status": "ERROR", "archive_bytes": None,
                        "restore_verified": False, "restore_detail": str(e)[:300],
                        "load_before": load_b, "load_after": bh.get_loadavg()}
            finally:
                shutil.rmtree(vdir, ignore_errors=True)

        results.append(test_prism_vault("--ultra", "ultra"))

        # 2. borg -C zstd,22 (multi-snapshot)
        def test_borg() -> dict:
            load_b = bh.get_loadavg()
            repo = td / "borg_repo"
            benv = bh.safe_env({"BORG_PASSPHRASE": "", "BORG_UNKNOWN_UNENCRYPTED_REPO_ACCESS_IS_OK": "yes"})
            t0 = time.perf_counter(); rss = 0
            try:
                bh.run_timed(["borg", "init", "-e", "none", str(repo)], env=benv, timeout_s=60)
                for s in snaps:
                    _, r, _ = bh.run_timed(["borg", "create", "-C", "zstd,22", f"{repo}::{s.name}", "."], cwd=s, env=benv, timeout_s=timeout_s)
                    rss = max(rss, r)
                enc_w = time.perf_counter() - t0
                _, repo_b, repo_alloc = bh.dir_stats(repo)
                t1 = time.perf_counter(); drss = 0; ok_all = True; detail = f"{len(snaps)} snaps"
                for s in snaps:
                    out_d = td / f"ext_borg_{s.name}"; out_d.mkdir(parents=True)
                    _, rd, _ = bh.run_timed(["borg", "extract", f"{repo}::{s.name}"], cwd=out_d, env=benv, timeout_s=timeout_s)
                    drss = max(drss, rd)
                    ok, det = bh.verify_extracted(manifests[s.name], out_d)
                    shutil.rmtree(out_d, ignore_errors=True)
                    if not ok:
                        ok_all = False; detail = f"{s.name}: {det}"; break
                dec_w = time.perf_counter() - t1
                return {"rival": "borg-zstd22", "status": "OK" if ok_all else "RESTORE_FAILED",
                        "archive_bytes": repo_b, "archive_allocated_bytes": repo_alloc,
                        "encode_wall_s": enc_w, "decode_wall_s": dec_w,
                        "encode_peak_rss_bytes": rss, "decode_peak_rss_bytes": drss,
                        "restore_verified": ok_all, "restore_detail": detail,
                        "load_before": load_b, "load_after": bh.get_loadavg()}
            except Exception as e:
                return {"rival": "borg-zstd22", "status": "ERROR", "archive_bytes": None,
                        "restore_verified": False, "restore_detail": str(e)[:300],
                        "load_before": load_b, "load_after": bh.get_loadavg()}
            finally:
                shutil.rmtree(repo, ignore_errors=True)

        results.append(test_borg())

        # 3. restic --compression max (multi-snapshot)
        def test_restic() -> dict:
            load_b = bh.get_loadavg()
            repo = td / "restic_repo"
            renv = bh.safe_env({"RESTIC_PASSWORD": "bench", "RESTIC_REPOSITORY": str(repo)})
            t0 = time.perf_counter(); rss = 0
            try:
                bh.run_timed(["restic", "init"], env=renv, timeout_s=60)
                for s in snaps:
                    _, r, _ = bh.run_timed(["restic", "backup", "--compression", "max", "--tag", s.name, "."], cwd=s, env=renv, timeout_s=timeout_s)
                    rss = max(rss, r)
                enc_w = time.perf_counter() - t0
                _, repo_b, repo_alloc = bh.dir_stats(repo)
                lst = subprocess.run(["restic", "snapshots", "--json"], env=renv, capture_output=True, text=True, check=True)
                sn_map = {item["tags"][0]: item["id"] for item in json.loads(lst.stdout) if item.get("tags")}
                t1 = time.perf_counter(); drss = 0; ok_all = True; detail = f"{len(snaps)} snaps"
                for s in snaps:
                    out_d = td / f"ext_restic_{s.name}"; out_d.mkdir(parents=True)
                    _, rd, _ = bh.run_timed(["restic", "restore", sn_map[s.name], "--target", str(out_d)], env=renv, timeout_s=timeout_s)
                    drss = max(drss, rd)
                    ok, det = bh.verify_extracted(manifests[s.name], out_d)
                    shutil.rmtree(out_d, ignore_errors=True)
                    if not ok:
                        ok_all = False; detail = f"{s.name}: {det}"; break
                dec_w = time.perf_counter() - t1
                return {"rival": "restic-max", "status": "OK" if ok_all else "RESTORE_FAILED",
                        "archive_bytes": repo_b, "archive_allocated_bytes": repo_alloc,
                        "encode_wall_s": enc_w, "decode_wall_s": dec_w,
                        "encode_peak_rss_bytes": rss, "decode_peak_rss_bytes": drss,
                        "restore_verified": ok_all, "restore_detail": detail,
                        "load_before": load_b, "load_after": bh.get_loadavg()}
            except Exception as e:
                return {"rival": "restic-max", "status": "ERROR", "archive_bytes": None,
                        "restore_verified": False, "restore_detail": str(e)[:300],
                        "load_before": load_b, "load_after": bh.get_loadavg()}
            finally:
                shutil.rmtree(repo, ignore_errors=True)

        results.append(test_restic())

        # 4. git gc --aggressive (measures total .git/ object+index+metadata bytes!)
        def test_git() -> dict:
            load_b = bh.get_loadavg()
            gdir = td / "git_work"; gdir.mkdir()
            genv = bh.safe_env({
                "GIT_AUTHOR_NAME": "bench", "GIT_AUTHOR_EMAIL": "bench@local",
                "GIT_COMMITTER_NAME": "bench", "GIT_COMMITTER_EMAIL": "bench@local",
            })
            t0 = time.perf_counter(); rss = 0
            try:
                bh.run_timed(["git", "init", "-q", "-b", "main"], cwd=gdir, env=genv, timeout_s=60)
                for idx, s in enumerate(snaps, 1):
                    for child in list(gdir.iterdir()):
                        if child.name == ".git":
                            continue
                        shutil.rmtree(child) if child.is_dir() else child.unlink()
                    shutil.copytree(s, gdir, dirs_exist_ok=True)
                    bh.run_timed(["git", "add", "-A"], cwd=gdir, env=genv, timeout_s=120)
                    bh.run_timed(["git", "commit", "-q", "--allow-empty", "-m", s.name], cwd=gdir, env=genv, timeout_s=120)
                    bh.run_timed(["git", "tag", s.name], cwd=gdir, env=genv, timeout_s=60)
                _, r, _ = bh.run_timed(["git", "gc", "--aggressive", "--quiet"], cwd=gdir, env=genv, timeout_s=timeout_s)
                rss = max(rss, r)
                enc_w = time.perf_counter() - t0
                _, repo_b, repo_alloc = bh.dir_stats(gdir / ".git")
                t1 = time.perf_counter(); ok_all = True; detail = f"{len(snaps)} tags"
                for s in snaps:
                    out_d = td / f"ext_git_{s.name}"; out_d.mkdir(parents=True)
                    raw_tar = subprocess.run(["git", "archive", "--format=tar", s.name], cwd=gdir, env=genv, check=True, capture_output=True).stdout
                    subprocess.run(["tar", "-xf", "-", "-C", str(out_d)], input=raw_tar, check=True)
                    ok, det = bh.verify_extracted(manifests[s.name], out_d)
                    shutil.rmtree(out_d, ignore_errors=True)
                    if not ok:
                        ok_all = False; detail = f"{s.name}: {det}"; break
                dec_w = time.perf_counter() - t1
                return {"rival": "git-gc-aggressive", "status": "OK" if ok_all else "RESTORE_FAILED",
                        "archive_bytes": repo_b, "archive_allocated_bytes": repo_alloc,
                        "encode_wall_s": enc_w, "decode_wall_s": dec_w,
                        "encode_peak_rss_bytes": rss, "decode_peak_rss_bytes": 0,
                        "restore_verified": ok_all, "restore_detail": detail,
                        "load_before": load_b, "load_after": bh.get_loadavg()}
            except Exception as e:
                return {"rival": "git-gc-aggressive", "status": "ERROR", "archive_bytes": None,
                        "restore_verified": False, "restore_detail": str(e)[:300],
                        "load_before": load_b, "load_after": bh.get_loadavg()}
            finally:
                shutil.rmtree(gdir, ignore_errors=True)

        results.append(test_git())

        # 5. zpaq -m5 & 7zz-solid-256m-fb273 across the full sequence directory
        full_manifest = bh.canonical_manifest(seq_dir)
        for rv in ("zpaq-m5", "7zz-solid-256m-extsort-fb273"):
            results.append(bh.run_rival(rv, seq_dir, False, td, full_manifest, prism_bin=prism_bin, timeout_s=timeout_s))
    finally:
        shutil.rmtree(td, ignore_errors=True)

    return {
        "sequence": seq_name,
        "snapshot_count": len(snaps),
        "input_logical_bytes": total_logical,
        "input_allocated_bytes": total_alloc,
        "results": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-scoreboard runner for dev_corpus_v1 (SB1..SB5) + all-four mode")
    ap.add_argument("--mode", choices=("scoreboards", "all-four"), default="scoreboards")
    ap.add_argument("--track", choices=("desktop", "codec"), default="desktop")
    ap.add_argument("--inputs", default=None, help="Comma-separated paths for --mode all-four (defaults to all4_calib_v1 trio)")
    ap.add_argument("--scoreboards", default="sb1,sb2,sb3,sb4,sb5", help="Comma-separated subset of sb1..sb5")
    ap.add_argument("--rivals", default="7zz-solid-256m-extsort-fb273,zpaq-m5,prism:max", help="Rivals for SB1..SB4")
    ap.add_argument("--prism-rival", default="prism:max", help="Fixed automatic Prism entrant for --mode all-four")
    ap.add_argument("--prism-bin", default=str(DEFAULT_PRISM_BIN))
    ap.add_argument("--comparison-tier", default="all4_panel_encode")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--output", required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    bh.check_disk_free_gib()
    prism_bin = Path(args.prism_bin).resolve()

    if args.mode == "all-four":
        import all_four_scorer as sc
        calib_root = PRISM_ROOT / "pzm-archive" / "target" / "archive-fixtures" / "all4_calib_v1"
        if args.inputs:
            targets = [Path(x.strip()).resolve() for x in args.inputs.split(",") if x.strip()]
        else:
            targets = sorted(p for p in calib_root.iterdir() if p.name != "manifest.json")
        all4_rivals = [
            "7zz-solid-256m-extsort-fb273",
            "7zz-fast-ms-off",
            "zpaq-m5",
            "paq8px-l8",
            "cmix-v21",
            args.prism_rival,
        ]
        workloads = []
        td = Path(tempfile.mkdtemp(prefix="all4_"))
        try:
            for item in targets:
                single = item.is_file()
                exp = bh.canonical_manifest(item)
                msha = bh.manifest_sha256(exp)
                common_tar = None
                tar_sha = None
                if args.track == "codec" and not single:
                    common_tar = td / f"{item.name}.tar"
                    bh.make_canonical_tar(item, common_tar, order="ext")
                    tar_sha = bh.sha256_file(common_tar)
                rows = []
                for rv in all4_rivals:
                    print(f"[all-four:{args.track}] {item.name} :: {rv}", flush=True)
                    row = bh.run_rival(
                        rv, item, single, td, exp, prism_bin=prism_bin, timeout_s=args.timeout,
                        track=args.track, comparison_tier=args.comparison_tier,
                        input_msha=msha, tar_stream_sha=tar_sha, common_tar=common_tar,
                    )
                    rows.append(row)
                    print(f"  -> {row['status']} B={row['archive_bytes']} enc={row['encode_wall_s']}s dec={row['decode_wall_s']}s codec_d={row['codec_dec_s']}s ver={row['verify_wall_s']}s ok={row['restore_verified']}", flush=True)
                workloads.append({"workload_id": item.name, "category": item.name, "rows": rows})
        finally:
            shutil.rmtree(td, ignore_errors=True)
        bundle = {
            "schema_version": 1,
            "is_smoke": args.smoke,
            "track": args.track,
            "comparison_tier": args.comparison_tier,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "workloads": workloads,
        }
        try:
            bundle["score_report"] = sc.validate_and_score(bundle)
        except sc.ScoringError as e:
            bundle["score_report"] = {"verdict": "REJECTED", "error": str(e)}
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out_p} (scorer verdict: {bundle['score_report']['verdict']})")
        return 0

    sbs = {s.strip().lower() for s in args.scoreboards.split(",") if s.strip()}
    rivals = [r.strip() for r in args.rivals.split(",") if r.strip()]
    out_data: dict = {
        "schema_version": 1,
        "is_smoke": args.smoke,
        "corpus_root": str(DEV_CORPUS),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scoreboards": {},
    }

    td = Path(tempfile.mkdtemp(prefix="dev_sb_"))
    try:
        def run_items(sb_key: str, items: List[Path], single: bool) -> List[dict]:
            rows = []
            for item in items:
                exp = bh.canonical_manifest(item)
                n_f, log_b, alloc_b = bh.dir_stats(item)
                res = [bh.run_rival(rv, item, single, td, exp, prism_bin=prism_bin, timeout_s=args.timeout) for rv in rivals]
                rows.append({"name": item.name, "files": n_f, "logical_bytes": log_b, "allocated_bytes": alloc_b, "results": res})
                print(f"[{sb_key}] {item.name} ({log_b:,} B): " + " | ".join(f"{r['rival']}={r['archive_bytes']}({r['status']})" for r in res), flush=True)
            return rows

        if "sb1" in sbs:
            out_data["scoreboards"]["sb1_single_files"] = run_items("sb1", sorted(p for p in (DEV_CORPUS / "sb1_single_files").iterdir() if p.is_file()), True)
        if "sb2" in sbs:
            out_data["scoreboards"]["sb2_ordinary_folders"] = run_items("sb2", sorted(p for p in (DEV_CORPUS / "sb2_ordinary_folders").iterdir() if p.is_dir()), False)
        if "sb3" in sbs:
            out_data["scoreboards"]["sb3_natural_collections"] = run_items("sb3", sorted(p for p in (DEV_CORPUS / "sb3_natural_collections").iterdir() if p.is_dir()), False)
        if "sb4" in sbs:
            out_data["scoreboards"]["sb4_hard_compressed_nested"] = run_items("sb4", sorted(p for p in (DEV_CORPUS / "sb4_hard_compressed_nested").iterdir() if p.is_dir()), False)
        if "sb5" in sbs:
            sb5_rows = []
            for seq_name in ("01_repo_history", "02_sqlite_json_csv_snapshots"):
                seq_dir = DEV_CORPUS / "sb5_versions_snapshots" / seq_name
                if seq_dir.is_dir():
                    sb5_rows.append(run_sb5_sequence(seq_name, seq_dir, prism_bin, timeout_s=args.timeout))
                    print(f"[sb5] {seq_name}: " + " | ".join(f"{r['rival']}={r['archive_bytes']}({r['status']})" for r in sb5_rows[-1]["results"]), flush=True)
            # Also benchmark 03_versioned_and_cross_arch_pairs as folder
            p3 = DEV_CORPUS / "sb5_versions_snapshots" / "03_versioned_and_cross_arch_pairs"
            if p3.is_dir():
                exp = bh.canonical_manifest(p3)
                _, lb, ab = bh.dir_stats(p3)
                res = [bh.run_rival(rv, p3, False, td, exp, prism_bin=prism_bin, timeout_s=args.timeout) for rv in rivals]
                sb5_rows.append({"sequence": p3.name, "snapshot_count": 1, "input_logical_bytes": lb, "input_allocated_bytes": ab, "results": res})
            out_data["scoreboards"]["sb5_versions_snapshots"] = sb5_rows
    finally:
        shutil.rmtree(td, ignore_errors=True)

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_data, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
