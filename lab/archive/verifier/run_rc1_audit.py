#!/usr/bin/env python3
"""Locked independent RC1 (c9c67f7) verification & quiet-host timed suite."""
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
VER = str(ROOT / "lab/archive/verifier/verify_restore.py")
MANS = ROOT / "lab/archive/verifier/manifests"
P3D = ROOT / "target/p3d"
P3A = ROOT / "target/teardown-p3a"
P3C1 = ROOT / "target/p3c1"
P3C2 = ROOT / "target/p3c2"
DESK = ROOT / "target/archive-fixtures/dev_desktop_perf"
RSS_RE = re.compile(r"^\s*(\d+)\s+maximum resident set size\s*$", re.MULTILINE)


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def timed(cmd: list[str], cwd: pathlib.Path | None = None, timeout: float = 300.0) -> dict:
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
        "stdout": p.stdout,
        "stderr": p.stderr[:400] if p.returncode else "",
    }


def pct_linear(vals: list[float], p: float) -> float:
    s = sorted(vals)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] if lo == hi else s[lo] + (k - lo) * (s[hi] - s[lo])


def paired_extract(name: str, pzm: pathlib.Path, zz: pathlib.Path, pairs: int, seed: int, expect_check=None) -> dict:
    rng = random.Random(seed)
    p_times, z_times = [], []
    p_rss, z_rss = [], []
    loads = []
    exact_ok = True
    with tempfile.TemporaryDirectory(prefix=f"rc1-pair-{name}-") as td:
        tdp = pathlib.Path(td)
        for i in range(pairs):
            order = ["prism", "7zz"] if rng.random() < 0.5 else ["7zz", "prism"]
            for tool in order:
                d = tdp / f"{i}_{tool}"
                d.mkdir()
                if tool == "prism":
                    r = timed([PRISM, "unpack", str(pzm), str(d), "--overwrite"])
                    p_times.append(r["wall_s"])
                    if r["rss_bytes"]:
                        p_rss.append(r["rss_bytes"])
                else:
                    r = timed(["7zz", "x", "-y", f"-o{d}", str(zz)])
                    z_times.append(r["wall_s"])
                    if r["rss_bytes"]:
                        z_rss.append(r["rss_bytes"])
                loads.append(max(r["load_before"], r["load_after"]))
                if r["rc"] != 0:
                    exact_ok = False
                elif i == 0 and expect_check is not None:
                    if not expect_check(d):
                        exact_ok = False
                shutil.rmtree(d, ignore_errors=True)
    p_med = statistics.median(p_times)
    z_med = statistics.median(z_times)
    return {
        "name": name,
        "pairs": pairs,
        "pzm_bytes": pzm.stat().st_size,
        "pzm_sha256": sha256_file(pzm),
        "zz_bytes": zz.stat().st_size,
        "savings_vs_7zz_pct": round(100.0 * (1.0 - pzm.stat().st_size / zz.stat().st_size), 3),
        "prism_times_s": [round(x, 5) for x in p_times],
        "zz_times_s": [round(x, 5) for x in z_times],
        "prism_med_s": round(p_med, 5),
        "zz_med_s": round(z_med, 5),
        "t_over_t7": round(p_med / z_med, 4),
        "t7_over_t": round(z_med / p_med, 4),
        "prism_max_rss_mib": round(max(p_rss) / 1048576, 2) if p_rss else None,
        "zz_max_rss_mib": round(max(z_rss) / 1048576, 2) if z_rss else None,
        "max_load1": round(max(loads), 2),
        "contended": max(loads) > 4.0,
        "exact_ok": exact_ok,
    }


def main() -> int:
    out: dict = {
        "commit": "c9c67f7",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "load_start": list(os.getloadavg()),
    }

    # 1. Backward compat (4/4) + 0555+xattr+-r + --strict-mac-meta ACL
    compat = []
    for label, path in [
        ("v1_demo", ROOT / "samples/demo_showcase.pzm"),
        ("v2_ba4ff0b_ac", P3A / "already_compressed.pzm"),
        ("v3_4f38933_ac8m", P3C1 / "ac_v3_8m.pzm"),
        ("p3c2_64f68d3_ord", P3C2 / "starter_ordinary_folder.pzm"),
    ]:
        r = timed([PRISM, "verify", str(path)])
        compat.append({"label": label, "rc": r["rc"], "s": round(r["wall_s"], 4), "rss_mib": round(r["rss_bytes"] / 1048576, 2) if r["rss_bytes"] else None})
    out["backward_compat"] = compat
    print("COMPAT:", compat, flush=True)

    with tempfile.TemporaryDirectory(prefix="rc1-sec-") as td:
        tdp = pathlib.Path(td)
        ro = tdp / "ro"; sub = ro / "locked"; sub.mkdir(parents=True)
        f = sub / "-f"; f.write_text("dash")
        subprocess.run(["/usr/bin/xattr", "-w", "--", "user.dirtag", "dir_ok", str(sub)], check=True)
        subprocess.run(["/usr/bin/xattr", "-w", "--", "-r", "dash_ok", str(f)], check=True)
        os.chmod(sub, 0o555)
        rp = tdp / "ro.pzm"
        r1 = subprocess.run([PRISM, "pack", str(ro), str(rp)], capture_output=True, text=True)
        r2 = subprocess.run([PRISM, "unpack", str(rp), str(tdp / "ro_out")], capture_output=True, text=True)
        os.chmod(sub, 0o755)
        if (tdp / "ro_out/locked").exists():
            os.chmod(tdp / "ro_out/locked", 0o755)
        vd = subprocess.run(["/usr/bin/xattr", "-p", "--", "user.dirtag", str(tdp / "ro_out/locked")], capture_output=True, text=True).stdout.strip()
        vf = subprocess.run(["/usr/bin/xattr", "-p", "--", "-r", str(tdp / "ro_out/locked/-f")], capture_output=True, text=True).stdout.strip()
        ad = tdp / "acl"; ad.mkdir(); af = ad / "a.txt"; af.write_text("hi")
        subprocess.run(["/bin/chmod", "+a", "everyone deny delete", str(af)], check=True)
        ra = subprocess.run([PRISM, "pack", str(ad), str(tdp / "a.pzm"), "--strict-mac-meta"], capture_output=True, text=True)
        subprocess.run(["/bin/chmod", "-RN", str(ad)], check=False)
        out["security_live"] = {"ro_xattr_dash_ok": (r1.returncode == 0 and r2.returncode == 0 and vd == "dir_ok" and vf == "dash_ok"), "strict_mac_meta_acl_rc": ra.returncode}
        print("SEC_LIVE:", out["security_live"], flush=True)

    # 2. Verify ALL 27 target/p3d/*.pzm: plain inspect + inspect --json + prism verify
    p3d_rows = []
    for arch in sorted(P3D.glob("*.pzm")):
        ri = subprocess.run([PRISM, "inspect", str(arch)], capture_output=True, text=True)
        rj = subprocess.run([PRISM, "inspect", str(arch), "--json"], capture_output=True, text=True)
        rv = subprocess.run([PRISM, "verify", str(arch)], capture_output=True, text=True)
        p3d_rows.append({
            "file": arch.name,
            "bytes": arch.stat().st_size,
            "sha256": sha256_file(arch)[:16],
            "inspect_plain_rc": ri.returncode,
            "inspect_json_rc": rj.returncode,
            "verify_rc": rv.returncode,
        })
    out["p3d_all27"] = p3d_rows
    print(f"P3D_ALL27: n={len(p3d_rows)} plain_ok={sum(r['inspect_plain_rc']==0 for r in p3d_rows)} json_ok={sum(r['inspect_json_rc']==0 for r in p3d_rows)} verify_ok={sum(r['verify_rc']==0 for r in p3d_rows)}", flush=True)

    # Verify Starter Trio against frozen manifests via verify_restore.py
    st_mans = []
    for label, pzm, man in [
        ("ordinary_folder", P3D / "starter_ordinary_folder.pzm", MANS / "ordinary_folder.manifest.json"),
        ("hard_single_file", P3D / "starter_blob_bin.pzm", MANS / "hard_single_file.manifest.json"),
        ("already_compressed_v3_8m", P3C1 / "ac_v3_8m.pzm", MANS / "already_compressed.manifest.json"),
        ("already_compressed_v3_64m", P3C1 / "ac_v3_64m.pzm", MANS / "already_compressed.manifest.json"),
    ]:
        vp = subprocess.run(["python3", VER, "verify-archive", str(pzm), str(man), "--prism-bin", PRISM, "--json"], capture_output=True, text=True)
        vj = json.loads(vp.stdout) if vp.returncode == 0 else {"structure_exact_pass": False}
        st_mans.append({"label": label, "bytes": pzm.stat().st_size, "exact": vj.get("structure_exact_pass")})
    out["starter_frozen_manifest_checks"] = st_mans
    print("STARTER_MAN:", st_mans, flush=True)

    # 3. 5-pair AB/BA randomized paired timing vs 7zz-fb273 on Starter Trio + echarts/k8s/dev_all4_10fam/dev_medium_3rival
    starter_paired = []
    for idx, (name, pzm, zz) in enumerate([
        ("ordinary_folder", P3D / "starter_ordinary_folder.pzm", P3A / "ordinary_folder.7z"),
        ("hard_single_file", P3D / "starter_blob_bin.pzm", P3A / "blob_bin.7z"),
        ("already_compressed_v3_8m", P3C1 / "ac_v3_8m.pzm", P3A / "already_compressed.7z"),
        ("already_compressed_v3_64m", P3C1 / "ac_v3_64m.pzm", P3A / "already_compressed.7z"),
    ]):
        res = paired_extract(name, pzm, zz, pairs=5, seed=20261221 + idx)
        # Escalate to 10 pairs if within ±10% of 0.80 threshold ([0.72, 0.88])
        if 0.72 <= res["t_over_t7"] <= 0.88:
            res = paired_extract(name, pzm, zz, pairs=10, seed=20261221 + 100 + idx)
        starter_paired.append(res)
        print("PAIRED:", name, res["pzm_bytes"], "vs", res["zz_bytes"], f"({res['savings_vs_7zz_pct']:+.2f}%)", f"p={res['prism_med_s']*1000:.1f}ms z={res['zz_med_s']*1000:.1f}ms T/T7={res['t_over_t7']} rss={res['prism_max_rss_mib']}MiB load={res['max_load1']}", flush=True)
    out["starter_paired"] = starter_paired

    # 4. Also time all 10 dev_all4_10fam + 10 dev_medium_3rival end-to-end 5-pair vs 7zz-fb273 (encode 7zz into temp)
    with tempfile.TemporaryDirectory(prefix="rc1-dev-") as td:
        tdp = pathlib.Path(td)
        d10_dir = ROOT / "target/archive-fixtures/dev_all4_10fam"
        d10_man = json.loads((ROOT / "lab/archive/rivals/dev_all4_10fam_manifest.json").read_text())
        d10_paired = []
        for idx, item in enumerate(d10_man["workloads"]):
            wid = item["name"]
            src = d10_dir / wid
            pzm = P3D / f"d10_{wid}.pzm"
            zz = tdp / f"d10_{wid}.7z"
            if src.is_dir():
                subprocess.run(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-ms=on", "-mfb=273", "-mqs=on", str(zz), "."], cwd=str(src), check=True, capture_output=True)
            else:
                subprocess.run(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-ms=on", "-mfb=273", "-mqs=on", str(zz), src.name], cwd=str(src.parent), check=True, capture_output=True)
            d10_paired.append(paired_extract(f"d10_{wid}", pzm, zz, pairs=5, seed=20261221 + 200 + idx))
        out["dev_all4_10fam_paired"] = d10_paired
        sum_p = sum(x["pzm_bytes"] for x in d10_paired)
        sum_z = sum(x["zz_bytes"] for x in d10_paired)
        sum_tp = sum(x["prism_med_s"] for x in d10_paired)
        sum_tz = sum(x["zz_med_s"] for x in d10_paired)
        print(f"DEV10: p={sum_p} z={sum_z} ({100*(1-sum_p/sum_z):+.2f}%) sumT/T7={sum_tp/sum_tz:.3f} medT7/T={statistics.median(x['t7_over_t'] for x in d10_paired):.3f} p95={pct_linear([x['t_over_t7'] for x in d10_paired], 0.95):.3f}", flush=True)

        # Also all4_calib_v1 5-pair vs 7zz-fb273 & 7zz-fast
        calib_dir = ROOT / "target/archive-fixtures/all4_calib_v1"
        calib_paired = []
        for idx, wid in enumerate(["01_masked_binary.bin", "02_code_file.js", "03_mixed_folder"]):
            src = calib_dir / wid
            pzm = P3D / f"calib_{wid}.pzm"
            zz = tdp / f"calib_{wid}.7z"
            zzf = tdp / f"calib_{wid}_fast.7z"
            if src.is_dir():
                subprocess.run(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-ms=on", "-mfb=273", "-mqs=on", str(zz), "."], cwd=str(src), check=True, capture_output=True)
                subprocess.run(["7zz", "a", "-bd", "-y", "-mx=1", "-ms=off", str(zzf), "."], cwd=str(src), check=True, capture_output=True)
            else:
                subprocess.run(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-ms=on", "-mfb=273", "-mqs=on", str(zz), src.name], cwd=str(src.parent), check=True, capture_output=True)
                subprocess.run(["7zz", "a", "-bd", "-y", "-mx=1", "-ms=off", str(zzf), src.name], cwd=str(src.parent), check=True, capture_output=True)
            cp = paired_extract(f"calib_{wid}", pzm, zz, pairs=5, seed=20261221 + 250 + idx)
            # Quick 5-run 7zz-fast extract median
            zf_times = []
            for k in range(5):
                df = tdp / f"zf_{idx}_{k}"; df.mkdir()
                zf_times.append(timed(["7zz", "x", "-y", f"-o{df}", str(zzf)])["wall_s"])
                shutil.rmtree(df, ignore_errors=True)
            cp["zz_fast_bytes"] = zzf.stat().st_size
            cp["zz_fast_med_s"] = round(statistics.median(zf_times), 5)
            calib_paired.append(cp)
        out["all4_calib_v1_paired"] = calib_paired
        print("CALIB:", [(x["name"], x["pzm_bytes"], x["zz_bytes"], x["t_over_t7"]) for x in calib_paired], flush=True)

        dm_dir = ROOT / "target/archive-fixtures/dev_medium_3rival"
        dm_man = json.loads((ROOT / "lab/archive/rivals/dev_medium_3rival_manifest.json").read_text())
        dm_paired = []
        for idx, item in enumerate(dm_man["workloads"]):
            wid = item["name"]
            src = dm_dir / wid
            pzm = P3D / f"med_{wid}.pzm"
            zz = tdp / f"med_{wid}.7z"
            if src.is_dir():
                subprocess.run(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-ms=on", "-mfb=273", "-mqs=on", str(zz), "."], cwd=str(src), check=True, capture_output=True)
            else:
                subprocess.run(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-ms=on", "-mfb=273", "-mqs=on", str(zz), src.name], cwd=str(src.parent), check=True, capture_output=True)
            dm_paired.append(paired_extract(f"med_{wid}", pzm, zz, pairs=5, seed=20261221 + 300 + idx))
        out["dev_medium_3rival_paired"] = dm_paired
        sum_p = sum(x["pzm_bytes"] for x in dm_paired)
        sum_z = sum(x["zz_bytes"] for x in dm_paired)
        sum_tp = sum(x["prism_med_s"] for x in dm_paired)
        sum_tz = sum(x["zz_med_s"] for x in dm_paired)
        print(f"DEVMED: p={sum_p} z={sum_z} ({100*(1-sum_p/sum_z):+.2f}%) sumT/T7={sum_tp/sum_tz:.3f} medT7/T={statistics.median(x['t7_over_t'] for x in dm_paired):.3f} p95={pct_linear([x['t_over_t7'] for x in dm_paired], 0.95):.3f}", flush=True)

        # 5. Desktop Perf Panel (G6): >= 64 MiB single file + 75.5 MB folder + 30 random-member queries
        desk_out: dict = {}
        large_file = DESK / "large_single_file.bin"
        lf_sha = sha256_file(large_file)
        lf_pzm = tdp / "large_single_file.pzm"
        lf_zz = tdp / "large_single_file.7z"
        ep = timed([PRISM, "pack", str(large_file), str(lf_pzm), "--profile", "max"], timeout=600)
        ez = timed(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-ms=on", "-mfb=273", "-mqs=on", str(lf_zz), large_file.name], cwd=str(DESK), timeout=600)
        def chk_lf(d: pathlib.Path) -> bool:
            cand = d / large_file.name
            return cand.exists() and sha256_file(cand) == lf_sha
        lf_pair = paired_extract("large_single_file", lf_pzm, lf_zz, pairs=5, seed=20261221 + 400, expect_check=chk_lf)
        lf_bytes = large_file.stat().st_size
        desk_out["large_single_file"] = {
            "raw_bytes": lf_bytes,
            "prism_enc_s": round(ep["wall_s"], 3),
            "prism_enc_rss_mib": round(ep["rss_bytes"] / 1048576, 1) if ep["rss_bytes"] else None,
            "zz_enc_s": round(ez["wall_s"], 3),
            "zz_enc_rss_mib": round(ez["rss_bytes"] / 1048576, 1) if ez["rss_bytes"] else None,
            "prism_restore_mb_per_s": round((lf_bytes / 1e6) / lf_pair["prism_med_s"], 2),
            "prism_restore_mib_per_s": round((lf_bytes / 1048576) / lf_pair["prism_med_s"], 2),
            "zz_restore_mb_per_s": round((lf_bytes / 1e6) / lf_pair["zz_med_s"], 2),
            **lf_pair,
        }
        print("DESK_LARGE_FILE:", desk_out["large_single_file"]["pzm_bytes"], "vs", desk_out["large_single_file"]["zz_bytes"],
              f"({lf_pair['savings_vs_7zz_pct']:+.2f}%)", f"p_MBs={desk_out['large_single_file']['prism_restore_mb_per_s']} z_MBs={desk_out['large_single_file']['zz_restore_mb_per_s']} T/T7={lf_pair['t_over_t7']} rss={lf_pair['prism_max_rss_mib']}MiB exact={lf_pair['exact_ok']}", flush=True)

        large_dir = DESK / "large_folder"
        ld_pzm = tdp / "large_folder.pzm"
        ld_zz = tdp / "large_folder.7z"
        epd = timed([PRISM, "pack", str(large_dir), str(ld_pzm), "--profile", "max"], timeout=600)
        ezd = timed(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-ms=on", "-mfb=273", "-mqs=on", str(ld_zz), "."], cwd=str(large_dir), timeout=600)
        ld_bytes = sum(p.stat().st_size for p in large_dir.rglob("*") if p.is_file())
        ld_pair = paired_extract("large_folder", ld_pzm, ld_zz, pairs=5, seed=20261221 + 500)
        # 30 unique begin/middle/end random-member cat queries
        rq = json.loads((DESK / "random_member_queries.json").read_text())
        q_times_ms = []
        q_rss = []
        q_ok = 0
        for item in rq["all_30"]:
            rel = item["rel"] if isinstance(item, dict) else item
            if rel.startswith("./"):
                rel = rel[2:]
            expected_sha = sha256_file(large_dir / rel)
            out_f = tdp / "cat_out.bin"
            cr = timed([PRISM, "cat", str(ld_pzm), rel, "-o", str(out_f)])
            ok = cr["rc"] == 0 and out_f.exists() and sha256_file(out_f) == expected_sha
            if ok:
                q_ok += 1
            q_times_ms.append(cr["wall_s"] * 1000.0)
            if cr["rss_bytes"]:
                q_rss.append(cr["rss_bytes"])
            if out_f.exists():
                out_f.unlink()
        desk_out["large_folder"] = {
            "raw_bytes": ld_bytes,
            "prism_enc_s": round(epd["wall_s"], 3),
            "prism_enc_rss_mib": round(epd["rss_bytes"] / 1048576, 1) if epd["rss_bytes"] else None,
            "zz_enc_s": round(ezd["wall_s"], 3),
            "prism_restore_mb_per_s": round((ld_bytes / 1e6) / ld_pair["prism_med_s"], 2),
            "zz_restore_mb_per_s": round((ld_bytes / 1e6) / ld_pair["zz_med_s"], 2),
            **ld_pair,
            "random_member_30": {
                "ok": q_ok,
                "total": len(rq["all_30"]),
                "p50_ms": round(statistics.median(q_times_ms), 2),
                "p95_ms": round(pct_linear(q_times_ms, 0.95), 2),
                "max_ms": round(max(q_times_ms), 2),
                "max_rss_mib": round(max(q_rss) / 1048576, 2) if q_rss else None,
                "times_ms": [round(x, 2) for x in q_times_ms],
            },
        }
        print("DESK_LARGE_DIR:", desk_out["large_folder"]["pzm_bytes"], "vs", desk_out["large_folder"]["zz_bytes"],
              f"({ld_pair['savings_vs_7zz_pct']:+.2f}%)", f"p_MBs={desk_out['large_folder']['prism_restore_mb_per_s']} z_MBs={desk_out['large_folder']['zz_restore_mb_per_s']} T/T7={ld_pair['t_over_t7']} rss={ld_pair['prism_max_rss_mib']}MiB cat_p50={desk_out['large_folder']['random_member_30']['p50_ms']}ms cat_p95={desk_out['large_folder']['random_member_30']['p95_ms']}ms ok={q_ok}/30", flush=True)
        out["desktop_perf"] = desk_out

    out["load_end"] = list(os.getloadavg())
    (ROOT / "lab/archive/verifier/rc1_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print("WROTE lab/archive/verifier/rc1_audit.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
