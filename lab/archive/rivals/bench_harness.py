#!/usr/bin/env python3
"""Version-pinned, fair competition benchmark harness for Prism Archive.

Measures exact serialized archive bytes (incl. ALL headers, sidecars, dicts,
patches, and repo indexes), filesystem allocated bytes (st_blocks * 512),
creation wall time, extraction wall time, peak RSS (/usr/bin/time -l),
temporary scratch disk peak, random-member extract timing where supported,
and host load before/after — and verifies EVERY output via fresh-process
byte-exact extraction against a canonical source SHA-256 manifest.

Safety rules enforced:
- HF_HUB_OFFLINE=1 forced in every subprocess environment.
- Refuses to run unless >= 40 GiB free on /System/Volumes/Data.
- Never modifies source input directory; compares extracted tree in an
  isolated temp dir with the source path NOT passed to the extractor.
- Marks smoke outputs explicitly as `is_smoke=True` and reminds callers that
  headline timings MUST be run by @arch-verifier under BENCHMARK LOCK.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

PRISM_ROOT = Path("/Users/rcourson/Documents/Vibe/Prism")
RIVALS_DIR = PRISM_ROOT / ".archive-rivals"
PAQ8PX_BIN = RIVALS_DIR / "paq8px" / "_build" / "paq8px"
CMIX_BIN = RIVALS_DIR / "cmix" / "cmix"
PREFLATE_WRAP_BIN = RIVALS_DIR / "preflate-rs" / "target" / "release" / "preflate-wrap"
RUST_BIN_DIR = "/Users/rcourson/.rustup/toolchains/1.100.0-aarch64-apple-darwin/bin"

MIN_FREE_DISK_GIB = 40.0
EXT_PRIORITY_ORDER = [
    # Group similar compressible content together fairly for solid 7zz/tar
    ".txt", ".md", ".html", ".xhtml", ".xml", ".svg", ".css",
    ".rs", ".py", ".go", ".c", ".h", ".ts", ".tsx", ".js", ".mjs", ".lua", ".zig", ".ex",
    ".json", ".jsonl", ".yaml", ".yml", ".toml", ".po",
    ".csv", ".tsv", ".sql", ".log",
    ".db", ".sqlite", ".gpkg", ".parquet", ".orc",
    ".bmp", ".tga", ".pgm", ".ppm", ".tif", ".tiff", ".wav", ".npy", ".nc", ".ttf", ".otf",
    ".bin", ".idx3", ".mat",
    ".pdf", ".docx", ".xlsx", ".pptx", ".epub", ".jar", ".zip", ".gz", ".tgz", ".xz", ".png", ".jpg", ".jpeg", ".flac",
]


def safe_env(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["LC_ALL"] = "C"
    env["TZ"] = "UTC"
    if RUST_BIN_DIR not in env.get("PATH", ""):
        env["PATH"] = f"{RUST_BIN_DIR}:{env.get('PATH', '')}"
    if extra:
        env.update(extra)
    return env


def check_disk_free_gib(path: Path = Path("/System/Volumes/Data")) -> float:
    st = os.statvfs(str(path))
    free_gib = (st.f_bavail * st.f_frsize) / (1024 ** 3)
    if free_gib < MIN_FREE_DISK_GIB:
        raise RuntimeError(f"Free disk {free_gib:.2f} GiB < hard floor {MIN_FREE_DISK_GIB:.1f} GiB")
    return free_gib


def get_loadavg() -> Dict[str, float]:
    l1, l5, l15 = os.getloadavg()
    return {"load1": round(l1, 3), "load5": round(l5, 3), "load15": round(l15, 3), "contended": l1 > 4.0}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_stats(root: Path) -> Tuple[int, int, int]:
    """Return (file_count, logical_bytes, allocated_bytes) for a file or dir."""
    if root.is_file():
        st = root.stat()
        return 1, st.st_size, st.st_blocks * 512
    n, log_b, alloc_b = 0, 0, 0
    for p in root.rglob("*"):
        if p.is_file() and not p.is_symlink():
            st = p.stat()
            n += 1
            log_b += st.st_size
            alloc_b += st.st_blocks * 512
    return n, log_b, alloc_b


def canonical_manifest(src: Path) -> Dict[str, dict]:
    """Build relative-path -> {size, sha256, mode, is_symlink, target} map."""
    out: Dict[str, dict] = {}
    if src.is_file():
        st = src.stat()
        out[src.name] = {"size": st.st_size, "sha256": sha256_file(src), "mode": st.st_mode & 0o777}
        return out
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src).as_posix()
        if p.is_symlink():
            out[rel] = {"type": "symlink", "target": os.readlink(p)}
        elif p.is_file():
            st = p.stat()
            out[rel] = {"type": "file", "size": st.st_size, "sha256": sha256_file(p), "mode": st.st_mode & 0o777}
    return out


def verify_extracted(expected: Dict[str, dict], extracted_root: Path, single_file_mode: bool = False) -> Tuple[bool, str]:
    actual: Dict[str, dict] = {}
    if single_file_mode:
        files = [p for p in extracted_root.rglob("*") if p.is_file() and not p.is_symlink()]
        if len(files) != 1:
            return False, f"expected 1 extracted file, found {len(files)}"
        exp_entry = next(iter(expected.values()))
        p = files[0]
        sz = p.stat().st_size
        sh = sha256_file(p)
        if sz != exp_entry["size"] or sh != exp_entry["sha256"]:
            return False, f"byte mismatch: got {sz} B {sh[:12]} != exp {exp_entry['size']} B {exp_entry['sha256'][:12]}"
        return True, "exact single-file byte match"

    # Unwrap single top-level directory if an archiver wrapped the folder name
    root = extracted_root
    entries = list(root.iterdir())
    if len(entries) == 1 and entries[0].is_dir() and entries[0].name not in {k.split("/")[0] for k in expected}:
        root = entries[0]

    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            actual[rel] = {"type": "symlink", "target": os.readlink(p)}
        elif p.is_file():
            st = p.stat()
            actual[rel] = {"type": "file", "size": st.st_size, "sha256": sha256_file(p), "mode": st.st_mode & 0o777}

    exp_keys = set(expected.keys())
    act_keys = set(actual.keys())
    if exp_keys != act_keys:
        missing = sorted(exp_keys - act_keys)[:5]
        extra = sorted(act_keys - exp_keys)[:5]
        return False, f"path mismatch: missing={missing} extra={extra}"
    for k in sorted(exp_keys):
        e, a = expected[k], actual[k]
        if e.get("type", "file") != a.get("type", "file"):
            return False, f"type mismatch at {k}"
        if e.get("type") == "symlink":
            if e["target"] != a["target"]:
                return False, f"symlink target mismatch at {k}"
        else:
            if e["size"] != a["size"] or e["sha256"] != a["sha256"]:
                return False, f"content mismatch at {k}: got {a['size']}/{a['sha256'][:10]} exp {e['size']}/{e['sha256'][:10]}"
    return True, f"exact match ({len(exp_keys)} entries)"


def parse_max_rss_bytes(stderr_text: str) -> int:
    # macOS `/usr/bin/time -l` prints `<bytes>  maximum resident set size`
    m = re.search(r"(\d+)\s+maximum resident set size", stderr_text)
    if m:
        return int(m.group(1))
    return 0


def run_timed(cmd: List[str], cwd: Optional[Path] = None, env: Optional[Dict[str, str]] = None,
              timeout_s: int = 1800, stdout_path: Optional[Path] = None) -> Tuple[float, int, str]:
    """Run command under /usr/bin/time -l; return (wall_s, max_rss_bytes, stderr_tail)."""
    wrapped = ["/usr/bin/time", "-l"] + cmd
    t0 = time.perf_counter()
    if stdout_path is not None:
        with stdout_path.open("wb") as out_f:
            proc = subprocess.run(wrapped, cwd=cwd, env=env or safe_env(), stdout=out_f, stderr=subprocess.PIPE, timeout=timeout_s)
    else:
        proc = subprocess.run(wrapped, cwd=cwd, env=env or safe_env(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout_s)
    wall = time.perf_counter() - t0
    err = proc.stderr.decode("utf-8", errors="replace")
    rss = parse_max_rss_bytes(err)
    if proc.returncode != 0:
        raise RuntimeError(f"cmd failed rc={proc.returncode}: {' '.join(cmd)}\n{err[-800:]}")
    return wall, rss, err[-400:]


def sorted_rel_files(src: Path, order: str) -> List[str]:
    files = [p for p in src.rglob("*") if p.is_file() and not p.is_symlink()]
    if order == "name":
        files.sort(key=lambda p: p.relative_to(src).as_posix())
    elif order == "ext":
        rank = {ext: i for i, ext in enumerate(EXT_PRIORITY_ORDER)}
        files.sort(key=lambda p: (rank.get(p.suffix.lower(), len(EXT_PRIORITY_ORDER)), p.suffix.lower(), p.stat().st_size, p.relative_to(src).as_posix()))
    elif order == "size":
        files.sort(key=lambda p: (p.stat().st_size, p.suffix.lower(), p.relative_to(src).as_posix()))
    elif order == "mime":
        def mime_bucket(p: Path) -> str:
            head = p.read_bytes()[:32]
            if head.startswith(b"%PDF"):
                return "05_pdf"
            if head.startswith(b"PK\x03\x04"):
                return "06_zip"
            if head.startswith(b"\x1f\x8b"):
                return "07_gzip"
            if head.startswith(b"\x89PNG"):
                return "08_png"
            if head.startswith(b"\xff\xd8\xff"):
                return "09_jpeg"
            if head.startswith(b"SQLite format 3"):
                return "03_sqlite"
            if head.startswith(b"BM"):
                return "04_bmp"
            if head.startswith(b"RIFF") and head[8:12] == b"WAVE":
                return "04_wav"
            if all(b in (9, 10, 13) or 32 <= b < 127 for b in head if True):
                return f"01_text_{p.suffix.lower()}"
            return f"02_bin_{p.suffix.lower()}"
        files.sort(key=lambda p: (mime_bucket(p), p.stat().st_size, p.relative_to(src).as_posix()))
    else:
        raise ValueError(f"Unknown order: {order}")
    return [p.relative_to(src).as_posix() for p in files]


def make_canonical_tar(src: Path, tar_path: Path, order: str = "name") -> None:
    """Create deterministic POSIX ustar tar (no macOS xattr noise)."""
    if src.is_file():
        with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tf:
            ti = tf.gettarinfo(str(src), arcname=src.name)
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            ti.mtime = 1766304000
            with src.open("rb") as f:
                tf.addfile(ti, f)
        return
    rels = sorted_rel_files(src, order)
    with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tf:
        for rel in rels:
            full = src / rel
            ti = tf.gettarinfo(str(full), arcname=rel)
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            ti.mtime = 1766304000
            with full.open("rb") as f:
                tf.addfile(ti, f)


def stage_tree_listfile(src: Path, list_path: Path, order: str) -> None:
    rels = sorted_rel_files(src, order)
    list_path.write_text("\n".join(rels) + "\n", encoding="utf-8")


def _stage_preflate_or_precomp(src: Path, work_dir: Path, mode: str) -> Tuple[Path, float, int, int]:
    """Transform each file via preflate-wrap (level 0-ish fast/19) or precomp; keep smaller or transformed."""
    stage = work_dir / f"stage_{mode}"
    stage.mkdir(parents=True, exist_ok=True)
    meta_entries = []
    tot_wall = 0.0
    peak_rss = 0
    files = [src] if src.is_file() else [p for p in sorted(src.rglob("*")) if p.is_file()]
    for p in files:
        rel = src.name if src.is_file() else p.relative_to(src).as_posix()
        dst_raw = stage / rel
        dst_raw.parent.mkdir(parents=True, exist_ok=True)
        if mode in ("preflate_rs", "preflate_rs_z22", "preflate_rs_raw"):
            out_p = stage / (rel + (".pflr" if mode == "preflate_rs_raw" else ".pfl"))
            out_p.parent.mkdir(parents=True, exist_ok=True)
            if mode == "preflate_rs_raw":
                enc_cmd = [str(PREFLATE_WRAP_BIN), "encode-raw", str(p), str(out_p), "4096"]
                dec_cmd = [str(PREFLATE_WRAP_BIN), "decode-raw", str(out_p)]
                kind_tag = "pflr"
            else:
                zlvl = "22" if mode == "preflate_rs_z22" else "1"
                enc_cmd = [str(PREFLATE_WRAP_BIN), "encode", str(p), str(out_p), zlvl, "4096"]
                dec_cmd = [str(PREFLATE_WRAP_BIN), "decode", str(out_p)]
                kind_tag = "pfl"
            try:
                w, r, _ = run_timed(enc_cmd, timeout_s=300)
                tot_wall += w
                peak_rss = max(peak_rss, r)
                # Keep preflate output ONLY if it verifies byte-exact AND (for z22) improves on raw size.
                if mode == "preflate_rs_z22" and out_p.stat().st_size >= p.stat().st_size:
                    out_p.unlink(missing_ok=True)
                else:
                    tmp_chk = work_dir / "_chk_pfl"
                    w2, r2, _ = run_timed(dec_cmd + [str(tmp_chk)], timeout_s=300)
                    peak_rss = max(peak_rss, r2)
                    if tmp_chk.stat().st_size == p.stat().st_size and sha256_file(tmp_chk) == sha256_file(p):
                        meta_entries.append({"rel": rel, "kind": kind_tag})
                        tmp_chk.unlink()
                        continue
                    tmp_chk.unlink(missing_ok=True)
                    out_p.unlink(missing_ok=True)
            except Exception:
                out_p.unlink(missing_ok=True)
            shutil.copy2(p, dst_raw)
            meta_entries.append({"rel": rel, "kind": "raw"})
        elif mode == "flac":
            if p.suffix.lower() == ".wav":
                out_p = stage / (rel + ".flac")
                out_p.parent.mkdir(parents=True, exist_ok=True)
                try:
                    w, r, _ = run_timed(["flac", "-8", "--keep-foreign-metadata-if-present", "--silent", "--force", str(p), "-o", str(out_p)], timeout_s=120)
                    tot_wall += w
                    peak_rss = max(peak_rss, r)
                    tmp_chk = work_dir / "_chk.wav"
                    run_timed(["flac", "-d", "--keep-foreign-metadata-if-present", "--silent", "--force", str(out_p), "-o", str(tmp_chk)], timeout_s=120)
                    if out_p.stat().st_size < p.stat().st_size and sha256_file(tmp_chk) == sha256_file(p):
                        meta_entries.append({"rel": rel, "kind": "flac"})
                        tmp_chk.unlink()
                        continue
                    tmp_chk.unlink(missing_ok=True)
                    out_p.unlink(missing_ok=True)
                except Exception:
                    out_p.unlink(missing_ok=True)
            shutil.copy2(p, dst_raw)
            meta_entries.append({"rel": rel, "kind": "raw"})
        elif mode == "precomp":
            out_p = stage / (rel + ".pcf")
            out_p.parent.mkdir(parents=True, exist_ok=True)
            try:
                w, r, _ = run_timed(["precomp", "-cn", "-o" + str(out_p), str(p)], timeout_s=300)
                tot_wall += w
                peak_rss = max(peak_rss, r)
                if out_p.exists() and out_p.stat().st_size > 0:
                    meta_entries.append({"rel": rel, "kind": "pcf"})
                    continue
            except Exception:
                out_p.unlink(missing_ok=True)
            shutil.copy2(p, dst_raw)
            meta_entries.append({"rel": rel, "kind": "raw"})
        elif mode == "cjxl":
            if p.suffix.lower() in (".jpg", ".jpeg"):
                out_p = stage / (rel + ".jxl")
                out_p.parent.mkdir(parents=True, exist_ok=True)
                try:
                    w, r, _ = run_timed(["cjxl", str(p), str(out_p), "--lossless_jpeg=1", "-e", "7"], timeout_s=120)
                    tot_wall += w
                    peak_rss = max(peak_rss, r)
                    if out_p.exists() and out_p.stat().st_size < p.stat().st_size:
                        meta_entries.append({"rel": rel, "kind": "jxl"})
                        continue
                    out_p.unlink(missing_ok=True)
                except Exception:
                    out_p.unlink(missing_ok=True)
            shutil.copy2(p, dst_raw)
            meta_entries.append({"rel": rel, "kind": "raw"})
    (stage / "_transform_manifest.json").write_text(json.dumps(meta_entries, separators=(",", ":")), encoding="utf-8")
    _, _, scratch_alloc = dir_stats(stage)
    return stage, tot_wall, peak_rss, scratch_alloc


def _unstage_preflate_or_precomp(staged_out: Path, final_out: Path) -> Tuple[float, int]:
    mf = json.loads((staged_out / "_transform_manifest.json").read_text(encoding="utf-8"))
    tot_wall = 0.0
    peak_rss = 0
    for ent in mf:
        rel, kind = ent["rel"], ent["kind"]
        dst = final_out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if kind == "raw":
            shutil.move(str(staged_out / rel), str(dst))
        elif kind == "pfl":
            w, r, _ = run_timed([str(PREFLATE_WRAP_BIN), "decode", str(staged_out / (rel + ".pfl")), str(dst)], timeout_s=300)
            tot_wall += w
            peak_rss = max(peak_rss, r)
        elif kind == "pflr":
            w, r, _ = run_timed([str(PREFLATE_WRAP_BIN), "decode-raw", str(staged_out / (rel + ".pflr")), str(dst)], timeout_s=300)
            tot_wall += w
            peak_rss = max(peak_rss, r)
        elif kind == "pcf":
            w, r, _ = run_timed(["precomp", "-r", "-o" + str(dst), str(staged_out / (rel + ".pcf"))], timeout_s=300)
            tot_wall += w
            peak_rss = max(peak_rss, r)
        elif kind == "jxl":
            w, r, _ = run_timed(["djxl", str(staged_out / (rel + ".jxl")), str(dst)], timeout_s=120)
            tot_wall += w
            peak_rss = max(peak_rss, r)
        elif kind == "flac":
            w, r, _ = run_timed(["flac", "-d", "--keep-foreign-metadata-if-present", "--silent", "--force", str(staged_out / (rel + ".flac")), "-o", str(dst)], timeout_s=120)
            tot_wall += w
            peak_rss = max(peak_rss, r)
    return tot_wall, peak_rss


def manifest_sha256(expected: Dict[str, dict]) -> str:
    canonical = json.dumps(expected, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def run_rival(rival: str, src: Path, is_single: bool, work_dir: Path, expected: Dict[str, dict],
              prism_bin: Optional[Path] = None, timeout_s: int = 1800, pick_member: Optional[str] = None,
              track: str = "desktop", comparison_tier: str = "overnight",
              config_mode: str = "auto_fixed", input_msha: Optional[str] = None,
              tar_stream_sha: Optional[str] = None, common_tar: Optional[Path] = None) -> dict:
    load_before = get_loadavg()
    enc_dir = work_dir / f"enc_{rival}"
    ext_dir = work_dir / f"ext_{rival}"
    enc_dir.mkdir(parents=True, exist_ok=True)
    ext_dir.mkdir(parents=True, exist_ok=True)

    # On Codec Track with a folder input, every entrant compresses the EXACT same canonical tar file.
    eff_is_single = is_single or (track == "codec" and common_tar is not None)
    eff_src = common_tar if (track == "codec" and common_tar is not None) else src
    msha = input_msha or manifest_sha256(expected)
    tsha = tar_stream_sha or (sha256_file(eff_src) if (track == "codec" and eff_src.is_file()) else None)

    rec: dict = {
        "rival": rival,
        "status": "OK",
        "track": track,
        "comparison_tier": comparison_tier,
        "config_mode": config_mode,
        "is_fast_extract_7zz": rival == "7zz-fast-ms-off",
        "input_manifest_sha256": msha,
        "tar_stream_sha256": tsha,
        "artifact_sha256": None,
        "size_artifact_sha256": None,
        "speed_artifact_sha256": None,
        "archive_bytes": None,
        "archive_allocated_bytes": None,
        "encode_wall_s": None,
        "decode_wall_s": None,
        "codec_enc_s": None,
        "codec_dec_s": None,
        "verify_wall_s": None,
        "random_extract_wall_s": None,
        "encode_peak_rss_bytes": None,
        "decode_peak_rss_bytes": None,
        "scratch_peak_bytes": 0,
        "restore_verified": False,
        "restore_detail": "",
        "load_before": load_before,
        "load_after": None,
        "command": "",
        "tier": "",
    }
    cwd = eff_src.parent if eff_is_single else eff_src
    target_arg = [eff_src.name] if eff_is_single else ["."]
    arc_for_sha: Optional[Path] = None

    try:
        if rival == "zip":
            rec["tier"] = "practical"
            arc = enc_dir / "out.zip"; arc_for_sha = arc
            rec["command"] = "zip -q -r out.zip ..."
            rec["encode_wall_s"], rec["encode_peak_rss_bytes"], _ = run_timed(["zip", "-q", "-r", str(arc)] + target_arg, cwd=cwd, timeout_s=timeout_s)
            rec["decode_wall_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["unzip", "-q", str(arc), "-d", str(ext_dir)], timeout_s=timeout_s)
            rec["codec_enc_s"], rec["codec_dec_s"] = rec["encode_wall_s"], rec["decode_wall_s"]
            if pick_member and not eff_is_single:
                rm_d = work_dir / f"rnd_{rival}"; rm_d.mkdir(exist_ok=True)
                rec["random_extract_wall_s"], _, _ = run_timed(["unzip", "-q", str(arc), pick_member, "-d", str(rm_d)], timeout_s=120)
            _, rec["archive_bytes"], rec["archive_allocated_bytes"] = dir_stats(arc)

        elif rival == "zip-9":
            rec["tier"] = "practical"
            arc = enc_dir / "out.zip"; arc_for_sha = arc
            rec["command"] = "zip -q -9 -r out.zip ..."
            rec["encode_wall_s"], rec["encode_peak_rss_bytes"], _ = run_timed(["zip", "-q", "-9", "-r", str(arc)] + target_arg, cwd=cwd, timeout_s=timeout_s)
            rec["decode_wall_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["unzip", "-q", str(arc), "-d", str(ext_dir)], timeout_s=timeout_s)
            rec["codec_enc_s"], rec["codec_dec_s"] = rec["encode_wall_s"], rec["decode_wall_s"]
            if pick_member and not eff_is_single:
                rm_d = work_dir / f"rnd_{rival}"; rm_d.mkdir(exist_ok=True)
                rec["random_extract_wall_s"], _, _ = run_timed(["unzip", "-q", str(arc), pick_member, "-d", str(rm_d)], timeout_s=120)
            _, rec["archive_bytes"], rec["archive_allocated_bytes"] = dir_stats(arc)

        elif rival in ("7zz-fast-ms-off", "7zz-ms-off", "7zz-solid-64m", "7zz-solid-256m", "7zz-solid-64m-extsort", "7zz-solid-256m-extsort", "7zz-solid-256m-extsort-fb273", "7zz-solid-256m-sizesort", "7zz-solid-256m-mimesort"):
            rec["tier"] = "practical" if ("64m" in rival or "ms-off" in rival) else "overnight"
            arc = enc_dir / "out.7z"; arc_for_sha = arc
            dict_sz = "256m" if "256m" in rival else "64m"
            solid = "off" if "ms-off" in rival else "on"
            lvl_flag = "-mx=1" if rival == "7zz-fast-ms-off" else "-mx=9"
            cmd = ["7zz", "a", "-bd", "-y", lvl_flag, f"-md={dict_sz}", f"-ms={solid}"]
            if "fb273" in rival:
                cmd.append("-mfb=273")
            cmd.append("-mqs=on" if "extsort" in rival else "-mqs=off")
            cmd.append(str(arc))
            cmd.extend(target_arg)
            rec["command"] = " ".join(cmd)
            rec["encode_wall_s"], rec["encode_peak_rss_bytes"], _ = run_timed(cmd, cwd=cwd, timeout_s=timeout_s)
            rec["decode_wall_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["7zz", "x", "-bd", "-y", f"-o{ext_dir}", str(arc)], timeout_s=timeout_s)
            rec["codec_enc_s"], rec["codec_dec_s"] = rec["encode_wall_s"], rec["decode_wall_s"]
            if pick_member and not eff_is_single:
                rm_d = work_dir / f"rnd_{rival}"; rm_d.mkdir(exist_ok=True)
                rec["random_extract_wall_s"], _, _ = run_timed(["7zz", "x", "-bd", "-y", f"-o{rm_d}", str(arc), pick_member], timeout_s=120)
            _, rec["archive_bytes"], rec["archive_allocated_bytes"] = dir_stats(arc)

        elif rival in ("tar+7zz-256m-name", "tar+7zz-256m-extsort", "tar+7zz-256m-sizesort", "tar+7zz-256m-mimesort"):
            rec["tier"] = "overnight"
            order = rival.rsplit("-", 1)[1].replace("sort", "")
            tar_p = enc_dir / "input.tar"
            t0_tar = time.perf_counter()
            make_canonical_tar(eff_src, tar_p, order=order)
            t_tar_enc = time.perf_counter() - t0_tar
            rec["scratch_peak_bytes"] = tar_p.stat().st_size
            arc = enc_dir / "out.tar.7z"; arc_for_sha = arc
            cmd = ["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", str(arc), str(tar_p)]
            rec["command"] = f"canonical_tar(order={order}) -> 7zz -mx=9 -md=256m"
            rec["codec_enc_s"], rec["encode_peak_rss_bytes"], _ = run_timed(cmd, timeout_s=timeout_s)
            rec["encode_wall_s"] = t_tar_enc + rec["codec_enc_s"]
            raw_d = work_dir / f"raw_{rival}"; raw_d.mkdir(parents=True, exist_ok=True)
            rec["codec_dec_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["7zz", "x", "-bd", "-y", f"-o{raw_d}", str(arc)], timeout_s=timeout_s)
            t0_td = time.perf_counter()
            with tarfile.open(raw_d / "input.tar", "r") as tf:
                tf.extractall(ext_dir)
            t_tar_dec = time.perf_counter() - t0_td
            rec["decode_wall_s"] = rec["codec_dec_s"] + t_tar_dec
            shutil.rmtree(raw_d, ignore_errors=True)
            _, rec["archive_bytes"], rec["archive_allocated_bytes"] = dir_stats(arc)

        elif rival in ("tar+xz-6", "tar+xz-9e", "tar+xz-9e-extsort", "tar+zstd-19", "tar+zstd-ultra22-long31", "tar+brotli-11", "tar+bzip2-9", "tar+lz4-9", "lrzip-z"):
            order = "ext" if rival.endswith("-extsort") else "name"
            t_tar_enc = 0.0
            if eff_is_single:
                inp = eff_src
                inp_scratch = 0
            else:
                tar_p = enc_dir / "input.tar"
                t0_tar = time.perf_counter()
                make_canonical_tar(src, tar_p, order=order)
                t_tar_enc = time.perf_counter() - t0_tar
                inp = tar_p
                inp_scratch = tar_p.stat().st_size
            rec["scratch_peak_bytes"] = inp_scratch
            if rival.startswith("tar+xz-6"):
                rec["tier"] = "practical"
                arc = enc_dir / "out.tar.xz"; arc_for_sha = arc
                rec["command"] = "xz -6 -T0 -c"
                rec["codec_enc_s"], rec["encode_peak_rss_bytes"], _ = run_timed(["xz", "-6", "-T0", "-c", str(inp)], timeout_s=timeout_s, stdout_path=arc)
                raw = ext_dir / "_d.tar" if not eff_is_single else ext_dir / eff_src.name
                rec["codec_dec_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["xz", "-d", "-c", str(arc)], timeout_s=timeout_s, stdout_path=raw)
            elif rival.startswith("tar+xz-9e"):
                rec["tier"] = "overnight"
                arc = enc_dir / "out.tar.xz"; arc_for_sha = arc
                rec["command"] = f"xz -9e -T0 -c (order={order})"
                rec["codec_enc_s"], rec["encode_peak_rss_bytes"], _ = run_timed(["xz", "-9e", "-T0", "-c", str(inp)], timeout_s=timeout_s, stdout_path=arc)
                raw = ext_dir / "_d.tar" if not eff_is_single else ext_dir / eff_src.name
                rec["codec_dec_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["xz", "-d", "-c", str(arc)], timeout_s=timeout_s, stdout_path=raw)
            elif rival == "tar+zstd-19":
                rec["tier"] = "practical"
                arc = enc_dir / "out.tar.zst"; arc_for_sha = arc
                rec["command"] = "zstd -19 -T0 -q"
                rec["codec_enc_s"], rec["encode_peak_rss_bytes"], _ = run_timed(["zstd", "-19", "-T0", "-q", "-f", str(inp), "-o", str(arc)], timeout_s=timeout_s)
                raw = ext_dir / "_d.tar" if not eff_is_single else ext_dir / eff_src.name
                rec["codec_dec_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["zstd", "-d", "-q", "-f", str(arc), "-o", str(raw)], timeout_s=timeout_s)
            elif rival == "tar+zstd-ultra22-long31":
                rec["tier"] = "overnight"
                arc = enc_dir / "out.tar.zst"; arc_for_sha = arc
                rec["command"] = "zstd --ultra -22 --long=31 -T0 -q"
                rec["codec_enc_s"], rec["encode_peak_rss_bytes"], _ = run_timed(["zstd", "--ultra", "-22", "--long=31", "-T0", "-q", "-f", str(inp), "-o", str(arc)], timeout_s=timeout_s)
                raw = ext_dir / "_d.tar" if not eff_is_single else ext_dir / eff_src.name
                rec["codec_dec_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["zstd", "-d", "--long=31", "-q", "-f", str(arc), "-o", str(raw)], timeout_s=timeout_s)
            elif rival == "tar+brotli-11":
                rec["tier"] = "overnight"
                arc = enc_dir / "out.tar.br"; arc_for_sha = arc
                rec["command"] = "brotli -q 11"
                rec["codec_enc_s"], rec["encode_peak_rss_bytes"], _ = run_timed(["brotli", "-q", "11", "-f", "-o", str(arc), str(inp)], timeout_s=timeout_s)
                raw = ext_dir / "_d.tar" if not eff_is_single else ext_dir / eff_src.name
                rec["codec_dec_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["brotli", "-d", "-f", "-o", str(raw), str(arc)], timeout_s=timeout_s)
            elif rival == "tar+bzip2-9":
                rec["tier"] = "practical"
                arc = enc_dir / "out.tar.bz2"; arc_for_sha = arc
                rec["command"] = "bzip2 -9 -c"
                rec["codec_enc_s"], rec["encode_peak_rss_bytes"], _ = run_timed(["bzip2", "-9", "-c", str(inp)], timeout_s=timeout_s, stdout_path=arc)
                raw = ext_dir / "_d.tar" if not eff_is_single else ext_dir / eff_src.name
                rec["codec_dec_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["bzip2", "-d", "-c", str(arc)], timeout_s=timeout_s, stdout_path=raw)
            elif rival == "tar+lz4-9":
                rec["tier"] = "practical"
                arc = enc_dir / "out.tar.lz4"; arc_for_sha = arc
                rec["command"] = "lz4 -9 -q"
                rec["codec_enc_s"], rec["encode_peak_rss_bytes"], _ = run_timed(["lz4", "-9", "-q", "-f", str(inp), str(arc)], timeout_s=timeout_s)
                raw = ext_dir / "_d.tar" if not eff_is_single else ext_dir / eff_src.name
                rec["codec_dec_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["lz4", "-d", "-q", "-f", str(arc), str(raw)], timeout_s=timeout_s)
            elif rival == "lrzip-z":
                rec["tier"] = "overnight"
                arc = enc_dir / "out.tar.lrz"; arc_for_sha = arc
                rec["command"] = "lrzip -z -q"
                rec["codec_enc_s"], rec["encode_peak_rss_bytes"], _ = run_timed(["lrzip", "-z", "-q", "-o", str(arc), str(inp)], timeout_s=timeout_s)
                raw = ext_dir / "_d.tar" if not eff_is_single else ext_dir / eff_src.name
                rec["codec_dec_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["lrzip", "-d", "-q", "-o", str(raw), str(arc)], timeout_s=timeout_s)
            rec["encode_wall_s"] = t_tar_enc + rec["codec_enc_s"]
            t_tar_dec = 0.0
            if not eff_is_single:
                t0_td = time.perf_counter()
                with tarfile.open(raw, "r") as tf:
                    tf.extractall(ext_dir)
                raw.unlink()
                t_tar_dec = time.perf_counter() - t0_td
            rec["decode_wall_s"] = rec["codec_dec_s"] + t_tar_dec
            _, rec["archive_bytes"], rec["archive_allocated_bytes"] = dir_stats(arc)

        elif rival in ("zpaq-m5", "zpaq-m5-1t"):
            rec["tier"] = "overnight" if rival == "zpaq-m5" else "extreme_research"
            threads = "4" if rival == "zpaq-m5" else "1"
            arc = enc_dir / "out.zpaq"; arc_for_sha = arc
            cmd = ["zpaq", "a", str(arc)] + target_arg + ["-m5", "-threads", threads]
            rec["command"] = " ".join(cmd)
            rec["encode_wall_s"], rec["encode_peak_rss_bytes"], _ = run_timed(cmd, cwd=cwd, timeout_s=timeout_s)
            rec["decode_wall_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["zpaq", "x", str(arc), "-to", str(ext_dir), "-threads", threads], timeout_s=timeout_s)
            rec["codec_enc_s"], rec["codec_dec_s"] = rec["encode_wall_s"], rec["decode_wall_s"]
            _, rec["archive_bytes"], rec["archive_allocated_bytes"] = dir_stats(arc)

        elif rival == "dwarfs-l9":
            rec["tier"] = "practical"
            arc = enc_dir / "out.dwarfs"; arc_for_sha = arc
            cmd = ["mkdwarfs", "-i", str(cwd if eff_is_single else src), "-o", str(arc), "--force", "-l", "9"]
            if eff_is_single:
                in_d = enc_dir / "single_in"; in_d.mkdir(); shutil.copy2(eff_src, in_d / eff_src.name)
                cmd[2] = str(in_d)
            rec["command"] = " ".join(cmd)
            rec["encode_wall_s"], rec["encode_peak_rss_bytes"], _ = run_timed(cmd, timeout_s=timeout_s)
            rec["decode_wall_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["dwarfsextract", "-i", str(arc), "-o", str(ext_dir)], timeout_s=timeout_s)
            rec["codec_enc_s"], rec["codec_dec_s"] = rec["encode_wall_s"], rec["decode_wall_s"]
            _, rec["archive_bytes"], rec["archive_allocated_bytes"] = dir_stats(arc)

        elif rival == "borg-zstd22":
            rec["tier"] = "practical"
            repo = enc_dir / "repo"
            benv = safe_env({"BORG_PASSPHRASE": "", "BORG_UNKNOWN_UNENCRYPTED_REPO_ACCESS_IS_OK": "yes"})
            rec["command"] = "borg init -e none && borg create -C zstd,22"
            run_timed(["borg", "init", "-e", "none", str(repo)], env=benv, timeout_s=60)
            rec["encode_wall_s"], rec["encode_peak_rss_bytes"], _ = run_timed(["borg", "create", "-C", "zstd,22", f"{repo}::snap1"] + target_arg, cwd=cwd, env=benv, timeout_s=timeout_s)
            rec["decode_wall_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["borg", "extract", f"{repo}::snap1"], cwd=ext_dir, env=benv, timeout_s=timeout_s)
            rec["codec_enc_s"], rec["codec_dec_s"] = rec["encode_wall_s"], rec["decode_wall_s"]
            _, rec["archive_bytes"], rec["archive_allocated_bytes"] = dir_stats(repo)
            h_repo = hashlib.sha256()
            for rf in sorted(p for p in repo.rglob("*") if p.is_file()):
                h_repo.update(rf.relative_to(repo).as_posix().encode("utf-8"))
                h_repo.update(sha256_file(rf).encode("ascii"))
            rec["artifact_sha256"] = rec["size_artifact_sha256"] = rec["speed_artifact_sha256"] = h_repo.hexdigest()

        elif rival == "restic-max":
            rec["tier"] = "practical"
            repo = enc_dir / "repo"
            renv = safe_env({"RESTIC_PASSWORD": "bench", "RESTIC_REPOSITORY": str(repo)})
            rec["command"] = "restic init && restic backup --compression max"
            run_timed(["restic", "init"], env=renv, timeout_s=60)
            rec["encode_wall_s"], rec["encode_peak_rss_bytes"], _ = run_timed(["restic", "backup", "--compression", "max"] + target_arg, cwd=cwd, env=renv, timeout_s=timeout_s)
            rec["decode_wall_s"], rec["decode_peak_rss_bytes"], _ = run_timed(["restic", "restore", "latest", "--target", str(ext_dir)], env=renv, timeout_s=timeout_s)
            rec["codec_enc_s"], rec["codec_dec_s"] = rec["encode_wall_s"], rec["decode_wall_s"]
            _, rec["archive_bytes"], rec["archive_allocated_bytes"] = dir_stats(repo)
            h_repo = hashlib.sha256()
            for rf in sorted(p for p in repo.rglob("*") if p.is_file()):
                h_repo.update(rf.relative_to(repo).as_posix().encode("utf-8"))
                h_repo.update(sha256_file(rf).encode("ascii"))
            rec["artifact_sha256"] = rec["size_artifact_sha256"] = rec["speed_artifact_sha256"] = h_repo.hexdigest()

        elif rival in ("precomp+7zz-256m", "precomp+7zz-256m-fb273", "preflate-rs-zstd22", "preflate-rs+7zz-256m", "preflate-rs-raw+7zz-256m-fb273", "cjxl+7zz-256m", "flac+7zz-256m"):
            rec["tier"] = "overnight"
            mode = {
                "precomp+7zz-256m": "precomp",
                "precomp+7zz-256m-fb273": "precomp",
                "preflate-rs-zstd22": "preflate_rs_z22",
                "preflate-rs+7zz-256m": "preflate_rs",
                "preflate-rs-raw+7zz-256m-fb273": "preflate_rs_raw",
                "cjxl+7zz-256m": "cjxl",
                "flac+7zz-256m": "flac",
            }[rival]
            stage, w_pre, r_pre, scratch_b = _stage_preflate_or_precomp(src, enc_dir, mode)
            rec["scratch_peak_bytes"] = scratch_b
            arc = enc_dir / "out.7z"; arc_for_sha = arc
            if rival == "preflate-rs-zstd22":
                # Context-only variant: stores already zstd-22 preflate containers + untransformed raw files in 7zz -mx=0 (no double-compression).
                w_7z, r_7z, _ = run_timed(["7zz", "a", "-bd", "-y", "-mx=0", str(arc), "."], cwd=stage, timeout_s=timeout_s)
                rec["command"] = "[context] preflate-wrap(zstd=22,max_chain=4096) + untransformed raw -> 7zz -mx=0 (all headers+manifest charged)"
            elif rival == "preflate-rs+7zz-256m":
                w_7z, r_7z, _ = run_timed(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-mqs=on", "-ms=on", str(arc), "."], cwd=stage, timeout_s=timeout_s)
                rec["command"] = "[note: preflate-container wraps non-JPEG in zstd=1] preflate_rs -> 7zz -mx=9 -md=256m -mqs=on -ms=on"
            elif rival in ("precomp+7zz-256m-fb273", "preflate-rs-raw+7zz-256m-fb273"):
                w_7z, r_7z, _ = run_timed(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-mfb=273", "-mqs=on", "-ms=on", str(arc), "."], cwd=stage, timeout_s=timeout_s)
                rec["command"] = f"{mode} -> 7zz -mx=9 -md=256m -mfb=273 -mqs=on -ms=on (uncompressed inner blocks, full solid cross-file matching)"
            else:
                w_7z, r_7z, _ = run_timed(["7zz", "a", "-bd", "-y", "-mx=9", "-md=256m", "-mqs=on", "-ms=on", str(arc), "."], cwd=stage, timeout_s=timeout_s)
                rec["command"] = f"{mode} -> 7zz -mx=9 -md=256m -mqs=on -ms=on"
            rec["codec_enc_s"] = w_7z
            rec["encode_wall_s"] = w_pre + w_7z
            rec["encode_peak_rss_bytes"] = max(r_pre, r_7z)
            un_stage = work_dir / f"unstage_{rival}"; un_stage.mkdir(parents=True, exist_ok=True)
            w_x, r_x, _ = run_timed(["7zz", "x", "-bd", "-y", f"-o{un_stage}", str(arc)], timeout_s=timeout_s)
            w_post, r_post = _unstage_preflate_or_precomp(un_stage, ext_dir)
            rec["codec_dec_s"] = w_x
            rec["decode_wall_s"] = w_x + w_post
            rec["decode_peak_rss_bytes"] = max(r_x, r_post)
            _, rec["archive_bytes"], rec["archive_allocated_bytes"] = dir_stats(arc)

        elif rival in ("paq8px-l5", "paq8px-l8"):
            rec["tier"] = "extreme_research"
            lvl = "-5" if rival == "paq8px-l5" else "-8"
            t_tar_enc = 0.0
            if eff_is_single:
                inp = eff_src
            else:
                tar_p = enc_dir / "input.tar"
                t0_tar = time.perf_counter()
                make_canonical_tar(src, tar_p, order="ext")
                t_tar_enc = time.perf_counter() - t0_tar
                inp = tar_p
                rec["scratch_peak_bytes"] = tar_p.stat().st_size
            arc = enc_dir / "out.paq8px"; arc_for_sha = arc
            rec["command"] = f"paq8px {lvl} (no external dict, track={track})"
            rec["codec_enc_s"], rec["encode_peak_rss_bytes"], _ = run_timed([str(PAQ8PX_BIN), lvl, str(inp), str(arc)], timeout_s=timeout_s)
            rec["encode_wall_s"] = t_tar_enc + rec["codec_enc_s"]
            raw = ext_dir / ("_d.tar" if not eff_is_single else eff_src.name)
            rec["codec_dec_s"], rec["decode_peak_rss_bytes"], _ = run_timed([str(PAQ8PX_BIN), "-d", str(arc), str(raw)], timeout_s=timeout_s)
            t_tar_dec = 0.0
            if not eff_is_single:
                t0_td = time.perf_counter()
                with tarfile.open(raw, "r") as tf:
                    tf.extractall(ext_dir)
                raw.unlink()
                t_tar_dec = time.perf_counter() - t0_td
            rec["decode_wall_s"] = rec["codec_dec_s"] + t_tar_dec
            _, rec["archive_bytes"], rec["archive_allocated_bytes"] = dir_stats(arc)

        elif rival == "cmix-v21":
            rec["tier"] = "extreme_research"
            t_tar_enc = 0.0
            if eff_is_single:
                inp = eff_src
            else:
                tar_p = enc_dir / "input.tar"
                t0_tar = time.perf_counter()
                make_canonical_tar(src, tar_p, order="ext")
                t_tar_enc = time.perf_counter() - t0_tar
                inp = tar_p
                rec["scratch_peak_bytes"] = tar_p.stat().st_size
            arc = enc_dir / "out.cmix"; arc_for_sha = arc
            rec["command"] = f"cmix -c (no external dict, track={track})"
            rec["codec_enc_s"], rec["encode_peak_rss_bytes"], _ = run_timed([str(CMIX_BIN), "-c", str(inp), str(arc)], timeout_s=timeout_s)
            rec["encode_wall_s"] = t_tar_enc + rec["codec_enc_s"]
            raw = ext_dir / ("_d.tar" if not eff_is_single else eff_src.name)
            rec["codec_dec_s"], rec["decode_peak_rss_bytes"], _ = run_timed([str(CMIX_BIN), "-d", str(arc), str(raw)], timeout_s=timeout_s)
            t_tar_dec = 0.0
            if not eff_is_single:
                t0_td = time.perf_counter()
                with tarfile.open(raw, "r") as tf:
                    tf.extractall(ext_dir)
                raw.unlink()
                t_tar_dec = time.perf_counter() - t0_td
            rec["decode_wall_s"] = rec["codec_dec_s"] + t_tar_dec
            _, rec["archive_bytes"], rec["archive_allocated_bytes"] = dir_stats(arc)

        elif rival.startswith("prism:"):
            if prism_bin is None or not prism_bin.exists():
                rec["status"] = "OPEN_UNAVAILABLE"
                rec["restore_detail"] = "prism binary not provided/found"
                rec["load_after"] = get_loadavg()
                return rec
            profile = rival.split(":", 1)[1]
            rec["tier"] = "practical" if profile in ("default", "fast", "balanced", "seekable") else "overnight"
            arc = enc_dir / "out.pzm"; arc_for_sha = arc
            if profile == "default":
                flags = []
            elif profile in ("fast", "balanced", "dense", "seekable", "max", "cm-compare"):
                flags = ["--profile", profile]
            elif profile.startswith("max+ablate:"):
                abls = [t for t in profile.split(":", 1)[1].split("+") if t]
                flags = ["--profile", "max"]
                for a in abls:
                    flags.extend(["--ablate", a])
            else:
                flags = [tok for tok in re.split(r"[+\s]+", profile) if tok]
            cmd = [str(prism_bin), "pack", str(eff_src), str(arc), *flags]
            rec["command"] = " ".join(cmd)
            rec["encode_wall_s"], rec["encode_peak_rss_bytes"], _ = run_timed(cmd, timeout_s=timeout_s)
            rec["decode_wall_s"], rec["decode_peak_rss_bytes"], _ = run_timed([str(prism_bin), "unpack", str(arc), str(ext_dir)], timeout_s=timeout_s)
            rec["codec_enc_s"], rec["codec_dec_s"] = rec["encode_wall_s"], rec["decode_wall_s"]
            if pick_member and not eff_is_single:
                rm_d = work_dir / f"rnd_{rival}"; rm_d.mkdir(exist_ok=True)
                rm_out = rm_d / Path(pick_member).name
                rec["random_extract_wall_s"], _, _ = run_timed([str(prism_bin), "cat", str(arc), pick_member, "-o", str(rm_out)], timeout_s=120)
            _, rec["archive_bytes"], rec["archive_allocated_bytes"] = dir_stats(arc)

        else:
            rec["status"] = "OPEN_UNAVAILABLE"
            rec["restore_detail"] = f"Unknown or unavailable rival: {rival}"
            rec["load_after"] = get_loadavg()
            return rec

        if arc_for_sha is not None and arc_for_sha.is_file():
            asha = sha256_file(arc_for_sha)
            rec["artifact_sha256"] = asha
            rec["size_artifact_sha256"] = asha
            rec["speed_artifact_sha256"] = asha

        t0_ver = time.perf_counter()
        if track == "codec" and common_tar is not None:
            ok, detail = verify_extracted(canonical_manifest(common_tar), ext_dir, single_file_mode=True)
        else:
            ok, detail = verify_extracted(expected, ext_dir, single_file_mode=eff_is_single)
        rec["verify_wall_s"] = round(time.perf_counter() - t0_ver, 6)
        rec["restore_verified"] = ok
        rec["restore_detail"] = detail
        if not ok:
            rec["status"] = "RESTORE_FAILED"
    except subprocess.TimeoutExpired:
        rec["status"] = "TIMEOUT"
        rec["restore_detail"] = f"exceeded timeout {timeout_s}s"
    except Exception as e:
        rec["status"] = "ERROR"
        rec["restore_detail"] = str(e)[:400]
    finally:
        rec["load_after"] = get_loadavg()
        shutil.rmtree(enc_dir, ignore_errors=True)
        shutil.rmtree(ext_dir, ignore_errors=True)
        rm_d = work_dir / f"rnd_{rival}"
        if rm_d.exists():
            shutil.rmtree(rm_d, ignore_errors=True)
        us_d = work_dir / f"unstage_{rival}"
        if us_d.exists():
            shutil.rmtree(us_d, ignore_errors=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description="Prism Archive fair competition benchmark harness")
    ap.add_argument("--input", required=True, help="Source folder or single file")
    ap.add_argument("--rivals", required=True, help="Comma-separated rival IDs")
    ap.add_argument("--output", required=True, help="Output JSON report path")
    ap.add_argument("--prism-bin", default=None, help="Path to prism release binary")
    ap.add_argument("--timeout", type=int, default=1800, help="Per-rival timeout (seconds)")
    ap.add_argument("--pick-member", default=None, help="Relative path for random-member extract timing")
    ap.add_argument("--track", choices=("desktop", "codec"), default="desktop", help="Codec track (identical tar/raw bytes) vs Desktop track (folder+metadata)")
    ap.add_argument("--comparison-tier", default="all4_panel_encode", help="Explicit resource tier recorded on every row")
    ap.add_argument("--smoke", action="store_true", help="Mark output clearly as smoke run (not locked headline)")
    args = ap.parse_args()

    free_gib = check_disk_free_gib()
    src = Path(args.input).resolve()
    if not src.exists():
        raise FileNotFoundError(src)
    is_single = src.is_file()
    n_files, log_bytes, alloc_bytes = dir_stats(src)
    expected = canonical_manifest(src)
    input_msha = manifest_sha256(expected)
    prism_bin = Path(args.prism_bin).resolve() if args.prism_bin else None
    rivals = [r.strip() for r in args.rivals.split(",") if r.strip()]

    pick_member = args.pick_member
    if not pick_member and not is_single:
        pick_member = sorted(expected.keys())[len(expected) // 2]

    work_dir = Path(tempfile.mkdtemp(prefix="prism_bench_"))
    try:
        common_tar = None
        tar_sha = None
        if args.track == "codec" and not is_single:
            common_tar = work_dir / "common_input.tar"
            make_canonical_tar(src, common_tar, order="ext")
            tar_sha = sha256_file(common_tar)
        rows = []
        for rv in rivals:
            check_disk_free_gib()
            print(f"[{rv}] ({args.track}) running on {src.name} ({log_bytes:,} B)...", flush=True)
            row = run_rival(
                rv, src, is_single, work_dir, expected,
                prism_bin=prism_bin, timeout_s=args.timeout, pick_member=pick_member,
                track=args.track, comparison_tier=args.comparison_tier,
                input_msha=input_msha, tar_stream_sha=tar_sha, common_tar=common_tar,
            )
            rows.append(row)
            ratio = (row["archive_bytes"] / log_bytes) if row["archive_bytes"] is not None and log_bytes else None
            print(f"  -> {row['status']} bytes={row['archive_bytes']} ({f'{ratio:.4f}' if ratio else 'n/a'}) enc={row['encode_wall_s']}s dec={row['decode_wall_s']}s ver={row['verify_wall_s']}s verify={row['restore_verified']}", flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    report = {
        "schema_version": 1,
        "is_smoke": args.smoke,
        "benchmark_lock_note": "SMOKE ONLY — not locked headline timing" if args.smoke else "Run under @arch-verifier BENCHMARK LOCK",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "input_path": str(src),
        "input_is_single_file": is_single,
        "input_file_count": n_files,
        "input_logical_bytes": log_bytes,
        "input_allocated_bytes": alloc_bytes,
        "disk_free_start_gib": round(free_gib, 2),
        "pick_member": pick_member,
        "results": rows,
    }
    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
