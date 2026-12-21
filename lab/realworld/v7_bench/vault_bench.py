#!/usr/bin/env python3
"""Reproducible 15-commit + 1-file/0-file incremental vault benchmark (stdlib-only).

Compares:
  1. prism vault (legacy PZM, --no-stat-cache)
  2. prism vault --v7 (PZS v7 auto L3 + PVM3 delta + single-fsync WAL + stat-cache)
  3. prism vault --ultra (PZS v7 ultra L9 + PVM3 delta + single-fsync WAL + stat-cache)
  4. separate tar + zstd -3 (15 revision archives)
  5. separate tar + zstd -19 (15 revision archives)
  6. git gc packfile reference (fresh repo containing only the 15 commits)
  7. optional dedup tools (restic / borg / kopia) — checked honestly; skipped if absent.

Reports:
  - Total physical footprint (ALL packs, manifests, indexes, WALs, sim.idx,
    stat_cache, pins, HEAD — zero excluded metadata!)
  - Storage amplification (physical_bytes / latest_logical_bytes and dedup ratio)
  - Write amplification (bytes written across incremental snapshots / bytes changed)
  - Read amplification (single-file selective restore vs latest logical bytes)
  - 1-file edit incremental snapshot latency & 0-file noop latency
  - 15/15 byte-exact SHA-256 tree verification for every executed method.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def run_checked(cmd: List[str], cwd: Optional[Path] = None, env: Optional[dict] = None) -> str:
    res = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"stdout: {res.stdout}\nstderr: {res.stderr}"
        )
    return res.stdout


def run_timed_rss(
    cmd: List[str],
    cwd: Optional[Path] = None,
    env: Optional[dict] = None,
) -> Tuple[float, int, str]:
    """Run cmd and return (elapsed_ms, peak_rss_bytes, stdout_text)."""
    is_macos = sys.platform == "darwin"
    time_bin = "/usr/bin/time" if os.path.exists("/usr/bin/time") else None
    wrapped = cmd
    if time_bin:
        wrapped = [time_bin, "-l"] + cmd if is_macos else [time_bin, "-v"] + cmd

    t0 = time.perf_counter()
    res = subprocess.run(wrapped, cwd=cwd, env=env, capture_output=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out_text = res.stdout.decode("utf-8", errors="replace")
    err_text = res.stderr.decode("utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(
            f"timed command failed ({res.returncode}): {' '.join(cmd)}\n"
            f"stdout: {out_text}\nstderr: {err_text}"
        )

    rss_bytes = 0
    if time_bin:
        if is_macos:
            m = re.search(r"^\s*(\d+)\s+maximum resident set size", err_text, re.M)
            if m:
                rss_bytes = int(m.group(1))
        else:
            m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", err_text)
            if m:
                rss_bytes = int(m.group(1)) * 1024
    return elapsed_ms, rss_bytes, out_text


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            fp = os.path.join(root, name)
            if not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total


def tree_digest(root: Path, ignore_git: bool = False) -> Tuple[str, int, int]:
    entries: List[Tuple[str, int, str]] = []
    total_bytes = 0
    for cur, dirs, files in os.walk(root):
        if ignore_git and ".git" in dirs:
            dirs.remove(".git")
        dirs.sort()
        files.sort()
        for name in files:
            full = Path(cur) / name
            rel = full.relative_to(root).as_posix()
            h = hashlib.sha256()
            size = 0
            with open(full, "rb") as f:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    h.update(chunk)
                    size += len(chunk)
            entries.append((rel, size, h.hexdigest()))
            total_bytes += size
    entries.sort()
    overall = hashlib.sha256()
    for rel, size, digest in entries:
        overall.update(f"{rel}\0{size}\0{digest}\n".encode("utf-8"))
    return overall.hexdigest(), len(entries), total_bytes


def select_commits(repo: Path, count: int) -> List[str]:
    out = run_checked(["git", "-C", str(repo), "rev-list", "--first-parent", "--reverse", "HEAD"])
    shas = [s.strip() for s in out.splitlines() if s.strip()]
    if len(shas) < count:
        raise RuntimeError(f"need at least {count} commits, found {len(shas)}")
    return shas[-count:]


def remove_empty_parents(path: Path, stop_at: Path) -> None:
    cur = path.parent
    while cur != stop_at and stop_at in cur.parents:
        try:
            cur.rmdir()
        except OSError:
            break
        cur = cur.parent


def write_git_blob(repo: Path, sha: str, rel_path: str, mode_str: str, dest_root: Path) -> int:
    dest = dest_root / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    blob = subprocess.run(
        ["git", "-C", str(repo), "show", f"{sha}:{rel_path}"],
        capture_output=True,
        check=True,
    ).stdout
    with open(dest, "wb") as f:
        f.write(blob)
    os.chmod(dest, 0o755 if mode_str == "100755" else 0o644)
    return len(blob)


def extract_initial_commit(repo: Path, sha: str, dest_root: Path) -> None:
    if dest_root.exists():
        shutil.rmtree(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    raw_tar = subprocess.run(
        ["git", "-C", str(repo), "archive", "--format=tar", sha],
        capture_output=True,
        check=True,
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        tf.extractall(dest_root)


def apply_commit_diff(repo: Path, prev_sha: str, sha: str, dest_root: Path) -> Tuple[int, int]:
    """Update dest_root in-place; return (changed_files, changed_bytes_written)."""
    raw = subprocess.run(
        ["git", "-C", str(repo), "diff", "--raw", "--no-renames", "-z", prev_sha, sha],
        capture_output=True,
        check=True,
    ).stdout
    parts = raw.split(b"\0")
    i = 0
    changed = 0
    bytes_written = 0
    while i < len(parts):
        hdr = parts[i]
        if not hdr:
            break
        fields = hdr.decode("utf-8").lstrip(":").split()
        new_mode = fields[1]
        status = fields[4]
        rel_path = parts[i + 1].decode("utf-8")
        i += 2
        if status.startswith("D"):
            fp = dest_root / rel_path
            if fp.exists():
                fp.unlink()
                remove_empty_parents(fp, dest_root)
            changed += 1
        elif status.startswith(("A", "M", "T")):
            if new_mode == "120000":
                raise RuntimeError(f"unexpected symlink in commit {sha}: {rel_path}")
            bytes_written += write_git_blob(repo, sha, rel_path, new_mode, dest_root)
            changed += 1
        else:
            raise RuntimeError(f"unexpected git diff status {status} for {rel_path}")
    return changed, bytes_written


def pick_sample_file(work_dir: Path) -> Tuple[str, int]:
    for name in ("README.md", "Cargo.toml"):
        p = work_dir / name
        if p.is_file():
            return name, p.stat().st_size
    for cur, dirs, files in os.walk(work_dir):
        dirs.sort()
        files.sort()
        for f in files:
            p = Path(cur) / f
            if p.is_file():
                return p.relative_to(work_dir).as_posix(), p.stat().st_size
    raise RuntimeError("no sample file found")


def bench_prism_vault(
    slug: str,
    name: str,
    prism_bin: Path,
    repo: Path,
    commits: List[str],
    expected: List[Tuple[str, int, int]],
    total_changed_bytes: int,
    base_dir: Path,
    extra_snap_flags: List[str],
) -> dict:
    work_dir = base_dir / f"{slug}_work"
    vault_dir = base_dir / f"{slug}_vault"
    restore_dir = base_dir / f"{slug}_restore"
    for p in (work_dir, vault_dir, restore_dir):
        if p.exists():
            shutil.rmtree(p)

    run_checked([str(prism_bin), "vault", "init", str(vault_dir)])

    snap_ms: List[float] = []
    cache_hits: List[int] = []
    files_hashed: List[int] = []
    snap_ids: List[str] = []
    peak_rss = 0
    inc_pack_bytes_sum = 0
    inc_meta_bytes_sum = 0

    for idx, sha in enumerate(commits):
        if idx == 0:
            extract_initial_commit(repo, sha, work_dir)
        else:
            apply_commit_diff(repo, commits[idx - 1], sha, work_dir)
        cmd = [
            str(prism_bin),
            "vault",
            "snapshot",
            str(vault_dir),
            str(work_dir),
            "--label",
            f"c{idx:02d}-{sha[:7]}",
            "--json",
        ] + extra_snap_flags
        ms, rss, out = run_timed_rss(cmd)
        data = json.loads(out)
        snap_ms.append(ms)
        peak_rss = max(peak_rss, rss)
        snap_ids.append(data["snapshot_id"])
        cache_hits.append(int(data.get("stat_cache_hits", 0)))
        files_hashed.append(int(data.get("files_hashed", 0)))
        if idx > 0:
            inc_pack_bytes_sum += int(data.get("pack_bytes", 0))
            inc_meta_bytes_sum += int(data.get("manifest_bytes", 0))

    # Measure 1-file edit + 0-file noop on a separate temp copy of HEAD inside the same vault!
    # Wait: keep 15-commit physical size measured BEFORE micro-edits.
    physical_bytes = dir_size_bytes(vault_dir)
    packs_bytes = dir_size_bytes(vault_dir / "packs")
    manifests_bytes = dir_size_bytes(vault_dir / "manifests")
    index_dir_bytes = dir_size_bytes(vault_dir / "index")
    wal_bytes = (vault_dir / "commit.wal").stat().st_size if (vault_dir / "commit.wal").exists() else 0
    keymeta_bytes = (vault_dir / "vault.keymeta").stat().st_size if (vault_dir / "vault.keymeta").exists() else 0

    key_flags: List[str] = []
    if "--key-file" in extra_snap_flags:
        kidx = extra_snap_flags.index("--key-file")
        key_flags = extra_snap_flags[kidx:kidx + 2]

    # Verify HEAD explicitly via CLI (full decompress + SHA-256).
    run_checked([str(prism_bin), "vault", "verify", str(vault_dir), "HEAD"] + key_flags)

    # Restore and verify all 15 revisions byte-exact against expected SHA-256.
    verified = 0
    latest_restore_ms = 0.0
    for idx, sid in enumerate(snap_ids):
        if restore_dir.exists():
            shutil.rmtree(restore_dir)
        ms, rss, _ = run_timed_rss(
            [str(prism_bin), "vault", "restore", str(vault_dir), sid, str(restore_dir)] + key_flags
        )
        peak_rss = max(peak_rss, rss)
        if idx == len(snap_ids) - 1:
            latest_restore_ms = ms
        got_digest, got_files, got_bytes = tree_digest(restore_dir)
        if (got_digest, got_files, got_bytes) != expected[idx]:
            raise RuntimeError(f"{name}: revision {idx} digest mismatch")
        verified += 1

    # Selective 1-file restore (read amplification check).
    sample_rel, sample_size = pick_sample_file(work_dir)
    single_out = base_dir / f"{slug}_single.bin"
    sel_ms, _, _ = run_timed_rss(
        [str(prism_bin), "vault", "restore-file", str(vault_dir), snap_ids[-1], sample_rel, str(single_out)] + key_flags
    )
    assert single_out.read_bytes() == (work_dir / sample_rel).read_bytes()
    single_out.unlink()

    # 0-file noop & 1-file edit latency (median of 3 runs on HEAD).
    # Durability tiers (FullFsync vs SyncData) and full-walk vs --changed are
    # ALWAYS measured and reported separately.
    noop_ms_runs = []
    for i in range(3):
        ms, _, out = run_timed_rss([
            str(prism_bin), "vault", "snapshot", str(vault_dir), str(work_dir),
            "--label", f"noop-{i}", "--json",
        ] + extra_snap_flags)
        noop_ms_runs.append(ms)
    one_file = work_dir / sample_rel
    orig_bytes = one_file.read_bytes()
    one_edit_ms_runs = []
    one_edit_pack_bytes = 0
    one_edit_manifest_bytes = 0
    for i in range(3):
        one_file.write_bytes(orig_bytes + f"\n# edit-{i}\n".encode("utf-8"))
        ms, _, out = run_timed_rss([
            str(prism_bin), "vault", "snapshot", str(vault_dir), str(work_dir),
            "--label", f"one-edit-{i}", "--json",
        ] + extra_snap_flags)
        d = json.loads(out)
        one_edit_ms_runs.append(ms)
        one_edit_pack_bytes = int(d.get("pack_bytes", 0))
        one_edit_manifest_bytes = int(d.get("manifest_bytes", 0))

    one_edit_sync_data_ms = None
    one_edit_changed_full_ms = None
    one_edit_changed_sync_ms = None
    one_edit_changed_deferred_ms = None
    one_edit_deferred_flush_ms = None
    if "--v7" in extra_snap_flags or "--ultra" in extra_snap_flags:
        sd_runs = []
        ch_full_runs = []
        ch_sd_runs = []
        ch_def_runs = []
        for i in range(3):
            one_file.write_bytes(orig_bytes + f"\n# sd-{i}\n".encode("utf-8"))
            ms, _, _ = run_timed_rss([
                str(prism_bin), "vault", "snapshot", str(vault_dir), str(work_dir),
                "--label", f"one-sd-{i}", "--sync-data", "--json",
            ] + extra_snap_flags)
            sd_runs.append(ms)
        for i in range(3):
            one_file.write_bytes(orig_bytes + f"\n# chf-{i}\n".encode("utf-8"))
            ms, _, _ = run_timed_rss([
                str(prism_bin), "vault", "snapshot", str(vault_dir), str(work_dir),
                "--label", f"one-chf-{i}", "--changed", sample_rel, "--json",
            ] + extra_snap_flags)
            ch_full_runs.append(ms)
        for i in range(3):
            one_file.write_bytes(orig_bytes + f"\n# chs-{i}\n".encode("utf-8"))
            ms, _, _ = run_timed_rss([
                str(prism_bin), "vault", "snapshot", str(vault_dir), str(work_dir),
                "--label", f"one-chs-{i}", "--changed", sample_rel, "--sync-data", "--json",
            ] + extra_snap_flags)
            ch_sd_runs.append(ms)
        for i in range(3):
            one_file.write_bytes(orig_bytes + f"\n# chd-{i}\n".encode("utf-8"))
            ms, _, _ = run_timed_rss([
                str(prism_bin), "vault", "snapshot", str(vault_dir), str(work_dir),
                "--label", f"one-chd-{i}", "--changed", sample_rel, "--deferred-flush", "--json",
            ] + extra_snap_flags)
            ch_def_runs.append(ms)
        fl_ms, _, _ = run_timed_rss([str(prism_bin), "vault", "flush", str(vault_dir)] + key_flags)
        one_edit_sync_data_ms = statistics.median(sd_runs)
        one_edit_changed_full_ms = statistics.median(ch_full_runs)
        one_edit_changed_sync_ms = statistics.median(ch_sd_runs)
        one_edit_changed_deferred_ms = statistics.median(ch_def_runs)
        one_edit_deferred_flush_ms = fl_ms
    one_file.write_bytes(orig_bytes)

    total_logical = sum(e[2] for e in expected)
    latest_logical = expected[-1][2]
    write_amp = (inc_pack_bytes_sum + inc_meta_bytes_sum) / max(1, total_changed_bytes)
    storage_amp = physical_bytes / max(1, latest_logical)
    read_amp_single = sample_size / max(1, latest_logical)  # logical ratio fetched

    shutil.rmtree(work_dir)
    shutil.rmtree(restore_dir)
    return {
        "mode": name,
        "physical_bytes": physical_bytes,
        "packs_bytes": packs_bytes,
        "manifests_bytes": manifests_bytes,
        "index_dir_bytes": index_dir_bytes,
        "wal_bytes": wal_bytes,
        "keymeta_bytes": keymeta_bytes,
        "total_logical_bytes": total_logical,
        "latest_logical_bytes": latest_logical,
        "dedup_ratio": total_logical / physical_bytes if physical_bytes else 0.0,
        "storage_amp_vs_latest": storage_amp,
        "write_amp_inc": write_amp,
        "init_ms": snap_ms[0],
        "median_inc_ms": statistics.median(snap_ms[1:]),
        "total_snap_ms": sum(snap_ms),
        "noop_med_ms": statistics.median(noop_ms_runs),
        "one_file_edit_med_ms": statistics.median(one_edit_ms_runs),
        "one_file_sync_data_med_ms": one_edit_sync_data_ms,
        "one_file_changed_full_fsync_med_ms": one_edit_changed_full_ms,
        "one_file_changed_sync_data_med_ms": one_edit_changed_sync_ms,
        "one_file_changed_deferred_med_ms": one_edit_changed_deferred_ms,
        "one_file_deferred_flush_ms": one_edit_deferred_flush_ms,
        "one_file_edit_pack_bytes": one_edit_pack_bytes,
        "one_file_edit_manifest_bytes": one_edit_manifest_bytes,
        "latest_restore_ms": latest_restore_ms,
        "selective_restore_ms": sel_ms,
        "selective_file_bytes": sample_size,
        "selective_logical_fraction": read_amp_single,
        "peak_rss_bytes": peak_rss,
        "verified": f"{verified}/{len(commits)}",
        "median_inc_cache_hits": int(statistics.median(cache_hits[1:])),
        "median_inc_files_hashed": int(statistics.median(files_hashed[1:])),
    }


def bench_tar_zstd(
    zstd_bin: str,
    level: int,
    repo: Path,
    commits: List[str],
    expected: List[Tuple[str, int, int]],
    total_changed_bytes: int,
    base_dir: Path,
) -> dict:
    name = f"tar+zstd -{level}"
    work_dir = base_dir / f"tz{level}_work"
    out_dir = base_dir / f"tz{level}_archives"
    restore_dir = base_dir / f"tz{level}_restore"
    for p in (work_dir, out_dir, restore_dir):
        if p.exists():
            shutil.rmtree(p)
    out_dir.mkdir(parents=True, exist_ok=True)

    snap_ms: List[float] = []
    archives: List[Path] = []
    peak_rss = 0
    inc_bytes_sum = 0

    for idx, sha in enumerate(commits):
        if idx == 0:
            extract_initial_commit(repo, sha, work_dir)
        else:
            apply_commit_diff(repo, commits[idx - 1], sha, work_dir)
        tar_path = base_dir / f"tz{level}_tmp.tar"
        zst_path = out_dir / f"rev_{idx:02d}.tar.zst"
        t0 = time.perf_counter()
        run_checked(["tar", "-cf", str(tar_path), "-C", str(work_dir), "."])
        _, rss, _ = run_timed_rss([zstd_bin, f"-{level}", "-q", "-f", str(tar_path), "-o", str(zst_path)])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tar_path.unlink()
        snap_ms.append(elapsed_ms)
        peak_rss = max(peak_rss, rss)
        if idx > 0:
            inc_bytes_sum += zst_path.stat().st_size
        archives.append(zst_path)

    verified = 0
    latest_restore_ms = 0.0
    for idx, zst_path in enumerate(archives):
        if restore_dir.exists():
            shutil.rmtree(restore_dir)
        restore_dir.mkdir(parents=True, exist_ok=True)
        tar_path = base_dir / f"tz{level}_dec.tar"
        t0 = time.perf_counter()
        _, rss, _ = run_timed_rss([zstd_bin, "-d", "-q", "-f", str(zst_path), "-o", str(tar_path)])
        run_checked(["tar", "-xf", str(tar_path), "-C", str(restore_dir)])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tar_path.unlink()
        peak_rss = max(peak_rss, rss)
        if idx == len(archives) - 1:
            latest_restore_ms = elapsed_ms
        if tree_digest(restore_dir) != expected[idx]:
            raise RuntimeError(f"{name}: revision {idx} digest mismatch")
        verified += 1

    physical_bytes = dir_size_bytes(out_dir)
    total_logical = sum(e[2] for e in expected)
    latest_logical = expected[-1][2]
    shutil.rmtree(work_dir)
    shutil.rmtree(restore_dir)
    return {
        "mode": name,
        "physical_bytes": physical_bytes,
        "packs_bytes": physical_bytes,
        "manifests_bytes": 0,
        "index_dir_bytes": 0,
        "wal_bytes": 0,
        "total_logical_bytes": total_logical,
        "latest_logical_bytes": latest_logical,
        "dedup_ratio": total_logical / physical_bytes if physical_bytes else 0.0,
        "storage_amp_vs_latest": physical_bytes / max(1, latest_logical),
        "write_amp_inc": inc_bytes_sum / max(1, total_changed_bytes),
        "init_ms": snap_ms[0],
        "median_inc_ms": statistics.median(snap_ms[1:]),
        "total_snap_ms": sum(snap_ms),
        "latest_restore_ms": latest_restore_ms,
        "peak_rss_bytes": peak_rss,
        "verified": f"{verified}/{len(commits)}",
    }


def bench_git_gc(
    repo: Path,
    commits: List[str],
    expected: List[Tuple[str, int, int]],
    total_changed_bytes: int,
    base_dir: Path,
) -> dict:
    git_dir = base_dir / "git_ref"
    restore_dir = base_dir / "git_restore"
    for p in (git_dir, restore_dir):
        if p.exists():
            shutil.rmtree(p)
    git_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(
        {
            "GIT_AUTHOR_NAME": "bench",
            "GIT_AUTHOR_EMAIL": "bench@example.invalid",
            "GIT_COMMITTER_NAME": "bench",
            "GIT_COMMITTER_EMAIL": "bench@example.invalid",
        }
    )
    snap_ms: List[float] = []
    ref_shas: List[str] = []
    peak_rss = 0
    for idx, sha in enumerate(commits):
        if idx == 0:
            extract_initial_commit(repo, sha, git_dir)
            run_checked(["git", "init", "-q", str(git_dir)], env=env)
        else:
            apply_commit_diff(repo, commits[idx - 1], sha, git_dir)
        t0 = time.perf_counter()
        run_checked(["git", "-C", str(git_dir), "add", "-A"], env=env)
        _, rss, _ = run_timed_rss(
            ["git", "-C", str(git_dir), "commit", "-q", "--allow-empty", "-m", f"c{idx:02d}"],
            env=env,
        )
        snap_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_rss = max(peak_rss, rss)
        ref_shas.append(run_checked(["git", "-C", str(git_dir), "rev-parse", "HEAD"], env=env).strip())

    run_checked(["git", "-C", str(git_dir), "gc", "--prune=now", "--quiet"], env=env)
    pack_bytes = dir_size_bytes(git_dir / ".git" / "objects" / "pack")
    total_git_bytes = dir_size_bytes(git_dir / ".git")

    verified = 0
    latest_restore_ms = 0.0
    for idx, rsha in enumerate(ref_shas):
        if restore_dir.exists():
            shutil.rmtree(restore_dir)
        restore_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        raw_tar = subprocess.run(
            ["git", "-C", str(git_dir), "archive", "--format=tar", rsha],
            capture_output=True,
            check=True,
        ).stdout
        with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
            tf.extractall(restore_dir)
        if idx == len(ref_shas) - 1:
            latest_restore_ms = (time.perf_counter() - t0) * 1000.0
        if tree_digest(restore_dir) != expected[idx]:
            raise RuntimeError(f"git gc: revision {idx} digest mismatch")
        verified += 1

    # 1-file edit commit latency for comparison.
    sample_rel, _ = pick_sample_file(git_dir)
    fp = git_dir / sample_rel
    orig = fp.read_bytes()
    one_edit_ms = []
    for i in range(3):
        fp.write_bytes(orig + f"\n# edit-{i}\n".encode("utf-8"))
        t0 = time.perf_counter()
        run_checked(["git", "-C", str(git_dir), "add", sample_rel], env=env)
        run_checked(["git", "-C", str(git_dir), "commit", "-q", "-m", f"e{i}"], env=env)
        one_edit_ms.append((time.perf_counter() - t0) * 1000.0)
    fp.write_bytes(orig)

    total_logical = sum(e[2] for e in expected)
    latest_logical = expected[-1][2]
    shutil.rmtree(restore_dir)
    return {
        "mode": "git gc (total .git/)",
        "physical_bytes": total_git_bytes,
        "packs_bytes": pack_bytes,
        "manifests_bytes": 0,
        "index_dir_bytes": 0,
        "wal_bytes": 0,
        "total_logical_bytes": total_logical,
        "latest_logical_bytes": latest_logical,
        "dedup_ratio": total_logical / total_git_bytes if total_git_bytes else 0.0,
        "storage_amp_vs_latest": total_git_bytes / max(1, latest_logical),
        "write_amp_inc": pack_bytes / max(1, total_changed_bytes),
        "init_ms": snap_ms[0],
        "median_inc_ms": statistics.median(snap_ms[1:]),
        "one_file_edit_med_ms": statistics.median(one_edit_ms),
        "total_snap_ms": sum(snap_ms),
        "latest_restore_ms": latest_restore_ms,
        "peak_rss_bytes": peak_rss,
        "verified": f"{verified}/{len(commits)}",
    }


def bench_restic(
    restic_bin: str,
    repo: Path,
    commits: List[str],
    expected: List[Tuple[str, int, int]],
    total_changed_bytes: int,
    base_dir: Path,
) -> dict:
    """Fair apples-to-apples benchmark of installed restic (default auto compression, always encrypted)."""
    work_dir = base_dir / "restic_work"
    repo_dir = base_dir / "restic_repo"
    cache_dir = base_dir / "restic_cache"
    restore_dir = base_dir / "restic_restore"
    for p in (work_dir, repo_dir, cache_dir, restore_dir):
        if p.exists():
            shutil.rmtree(p)
    repo_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env.update(
        {
            "RESTIC_REPOSITORY": str(repo_dir),
            "RESTIC_PASSWORD": "prism-bench-password",
            "RESTIC_CACHE_DIR": str(cache_dir),
        }
    )
    run_checked([restic_bin, "init", "--json"], env=env)

    snap_ms: List[float] = []
    snap_ids: List[str] = []
    peak_rss = 0
    inc_packed_sum = 0
    for idx, sha in enumerate(commits):
        if idx == 0:
            extract_initial_commit(repo, sha, work_dir)
        else:
            apply_commit_diff(repo, commits[idx - 1], sha, work_dir)
        ms, rss, out = run_timed_rss(
            [restic_bin, "backup", "--json", "--tag", f"c{idx:02d}", "."],
            cwd=work_dir,
            env=env,
        )
        snap_ms.append(ms)
        peak_rss = max(peak_rss, rss)
        summary = None
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("message_type") == "summary":
                summary = obj
        if not summary or not summary.get("snapshot_id"):
            raise RuntimeError(f"restic backup missing summary JSON: {out}")
        snap_ids.append(summary["snapshot_id"])
        if idx > 0:
            inc_packed_sum += int(summary.get("data_added_packed", 0))

    # Measure total repo footprint (data + index + snapshots + keys + config + locks).
    repo_bytes = dir_size_bytes(repo_dir)
    cache_bytes = dir_size_bytes(cache_dir)
    packs_bytes = dir_size_bytes(repo_dir / "data")
    index_bytes = dir_size_bytes(repo_dir / "index")
    snapshots_bytes = dir_size_bytes(repo_dir / "snapshots")

    verified = 0
    latest_restore_ms = 0.0
    for idx, sid in enumerate(snap_ids):
        if restore_dir.exists():
            shutil.rmtree(restore_dir)
        restore_dir.mkdir(parents=True, exist_ok=True)
        ms, rss, _ = run_timed_rss(
            [restic_bin, "restore", sid, "--target", str(restore_dir)],
            env=env,
        )
        peak_rss = max(peak_rss, rss)
        if idx == len(snap_ids) - 1:
            latest_restore_ms = ms
        if tree_digest(restore_dir) != expected[idx]:
            raise RuntimeError(f"restic: revision {idx} digest mismatch")
        verified += 1

    sample_rel, sample_size = pick_sample_file(work_dir)
    sel_dir = base_dir / "restic_sel"
    if sel_dir.exists():
        shutil.rmtree(sel_dir)
    sel_dir.mkdir(parents=True, exist_ok=True)
    sel_ms, _, _ = run_timed_rss(
        [restic_bin, "restore", snap_ids[-1], "--target", str(sel_dir), "--include", f"/{sample_rel}"],
        env=env,
    )
    assert (sel_dir / sample_rel).read_bytes() == (work_dir / sample_rel).read_bytes()
    shutil.rmtree(sel_dir)

    noop_runs: List[float] = []
    for i in range(3):
        ms, _, _ = run_timed_rss(
            [restic_bin, "backup", "--json", "--tag", f"noop-{i}", "."],
            cwd=work_dir,
            env=env,
        )
        noop_runs.append(ms)
    fp = work_dir / sample_rel
    orig = fp.read_bytes()
    one_edit_runs: List[float] = []
    one_edit_packed = 0
    for i in range(3):
        fp.write_bytes(orig + f"\n# edit-{i}\n".encode("utf-8"))
        ms, _, out = run_timed_rss(
            [restic_bin, "backup", "--json", "--tag", f"one-{i}", "."],
            cwd=work_dir,
            env=env,
        )
        one_edit_runs.append(ms)
        for line in out.splitlines():
            if line.strip():
                obj = json.loads(line)
                if obj.get("message_type") == "summary":
                    one_edit_packed = int(obj.get("data_added_packed", 0))
    fp.write_bytes(orig)

    total_logical = sum(e[2] for e in expected)
    latest_logical = expected[-1][2]
    shutil.rmtree(work_dir)
    shutil.rmtree(restore_dir)
    return {
        "mode": "restic (auto, encrypted)",
        "physical_bytes": repo_bytes,
        "restic_cache_bytes": cache_bytes,
        "packs_bytes": packs_bytes,
        "manifests_bytes": snapshots_bytes,
        "index_dir_bytes": index_bytes,
        "wal_bytes": 0,
        "total_logical_bytes": total_logical,
        "latest_logical_bytes": latest_logical,
        "dedup_ratio": total_logical / repo_bytes if repo_bytes else 0.0,
        "storage_amp_vs_latest": repo_bytes / max(1, latest_logical),
        "write_amp_inc": inc_packed_sum / max(1, total_changed_bytes),
        "init_ms": snap_ms[0],
        "median_inc_ms": statistics.median(snap_ms[1:]),
        "total_snap_ms": sum(snap_ms),
        "noop_med_ms": statistics.median(noop_runs),
        "one_file_edit_med_ms": statistics.median(one_edit_runs),
        "one_file_edit_pack_bytes": one_edit_packed,
        "latest_restore_ms": latest_restore_ms,
        "selective_restore_ms": sel_ms,
        "selective_file_bytes": sample_size,
        "selective_logical_fraction": sample_size / max(1, latest_logical),
        "peak_rss_bytes": peak_rss,
        "verified": f"{verified}/{len(commits)}",
    }


def detect_optional_tools() -> Dict[str, Optional[str]]:
    return {name: shutil.which(name) for name in ("restic", "borg", "kopia")}


def fmt_mb(n: int) -> str:
    return f"{n / (1024 * 1024):.2f} MiB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument("--prism-bin", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--commits", type=int, default=15)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    repo = args.repo.resolve()
    prism_bin = (args.prism_bin or (repo / "target" / "w-vault" / "release" / "prism")).resolve()
    if not prism_bin.is_file():
        raise SystemExit(f"prism binary not found: {prism_bin}")
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise SystemExit("zstd binary not found on PATH")
    work_dir = (args.work_dir or (repo / "target" / "w-vault" / "tmp" / "vault_bench")).resolve()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    optional_tools = detect_optional_tools()
    commits = select_commits(repo, args.commits)
    print(f"Benchmarking {len(commits)} commits: {commits[0][:7]} .. {commits[-1][:7]}")
    print(f"Platform: {platform.platform()} / {platform.machine()} | prism: {prism_bin}")
    print(f"Optional dedup tools: { {k: (v or 'not installed') for k, v in optional_tools.items()} }")

    gt_dir = work_dir / "ground_truth"
    expected: List[Tuple[str, int, int]] = []
    total_changed_bytes = 0
    for idx, sha in enumerate(commits):
        if idx == 0:
            extract_initial_commit(repo, sha, gt_dir)
        else:
            _, bw = apply_commit_diff(repo, commits[idx - 1], sha, gt_dir)
            total_changed_bytes += bw
        expected.append(tree_digest(gt_dir))
    shutil.rmtree(gt_dir)
    total_logical = sum(e[2] for e in expected)
    print(
        f"Total logical: {total_logical:,} B ({fmt_mb(total_logical)}) | "
        f"Incremental bytes changed: {total_changed_bytes:,} B"
    )

    key_path = work_dir / "bench_vault.key"
    key_path.write_text("0123456789abcdef" * 4 + "\n", encoding="utf-8")

    results = [
        bench_prism_vault(
            "legacy", "prism vault (legacy PZM, no-cache)", prism_bin, repo,
            commits, expected, total_changed_bytes, work_dir, ["--no-stat-cache"],
        ),
        bench_prism_vault(
            "v7", "prism vault --v7 (PVM3+WAL)", prism_bin, repo,
            commits, expected, total_changed_bytes, work_dir, ["--v7"],
        ),
        bench_prism_vault(
            "v7-enc", "prism vault --v7 (PVAE encrypted)", prism_bin, repo,
            commits, expected, total_changed_bytes, work_dir, ["--v7", "--key-file", str(key_path)],
        ),
        bench_prism_vault(
            "ultra", "prism vault --ultra (PVM3+WAL)", prism_bin, repo,
            commits, expected, total_changed_bytes, work_dir, ["--ultra"],
        ),
        bench_tar_zstd(zstd_bin, 3, repo, commits, expected, total_changed_bytes, work_dir),
        bench_tar_zstd(zstd_bin, 19, repo, commits, expected, total_changed_bytes, work_dir),
        bench_git_gc(repo, commits, expected, total_changed_bytes, work_dir),
    ]
    if optional_tools.get("restic"):
        results.append(
            bench_restic(optional_tools["restic"], repo, commits, expected, total_changed_bytes, work_dir)
        )

    print()
    hdr = (
        f"{'Mode':<36} {'Total Phys':>12} {'Packs':>10} {'StAmp':>6} {'WrAmp':>6} "
        f"{'MedInc ms':>9} {'1-File ms':>9} {'Noop ms':>8} {'Restore':>9} {'RSS':>8} {'Ver':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        one_s = f"{r['one_file_edit_med_ms']:.1f}" if "one_file_edit_med_ms" in r else "n/a"
        noop_s = f"{r['noop_med_ms']:.1f}" if "noop_med_ms" in r else "n/a"
        print(
            f"{r['mode']:<36} {r['physical_bytes']:>10,} B {r['packs_bytes']:>8,} B "
            f"{r['storage_amp_vs_latest']:>5.2f}x {r['write_amp_inc']:>5.2f}x "
            f"{r['median_inc_ms']:>9.1f} {one_s:>9} {noop_s:>8} "
            f"{r['latest_restore_ms']:>8.1f}m {r['peak_rss_bytes']/(1024*1024):>6.1f}M "
            f"{r['verified']:>5}"
        )
    print()
    for r in results:
        if r["mode"].startswith("prism vault"):
            extra_ms = ""
            if r.get("one_file_changed_full_fsync_med_ms") is not None:
                extra_ms = (
                    f", 1-file full/SyncData={r['one_file_sync_data_med_ms']:.1f} ms"
                    f", --changed/FullFsync={r['one_file_changed_full_fsync_med_ms']:.1f} ms"
                    f", --changed/SyncData={r['one_file_changed_sync_data_med_ms']:.1f} ms"
                    f", --changed/DeferredFlush(non-durable)={r['one_file_changed_deferred_med_ms']:.1f} ms"
                    f" + flush={r['one_file_deferred_flush_ms']:.1f} ms"
                )
            print(
                f"  {r['mode']}: packs={r['packs_bytes']:,} B, manifests={r['manifests_bytes']:,} B, "
                f"index_dir={r['index_dir_bytes']:,} B, wal={r['wal_bytes']:,} B, "
                f"keymeta={r['keymeta_bytes']} B, "
                f"1-file pack={r['one_file_edit_pack_bytes']} B / man={r['one_file_edit_manifest_bytes']} B, "
                f"sel_restore={r['selective_restore_ms']:.1f} ms{extra_ms}"
            )

        elif r["mode"].startswith("restic"):
            print(
                f"  {r['mode']}: data={r['packs_bytes']:,} B, snapshots={r['manifests_bytes']:,} B, "
                f"index={r['index_dir_bytes']:,} B, cache(external)={r['restic_cache_bytes']:,} B, "
                f"1-file data_added_packed={r['one_file_edit_pack_bytes']} B, "
                f"sel_restore={r['selective_restore_ms']:.1f} ms"
            )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "note": "Directional Phase 9A timings unless run uncontended in Phase 9B.",
                    "commits": commits,
                    "platform": platform.platform(),
                    "machine": platform.machine(),
                    "total_logical_bytes": total_logical,
                    "total_changed_bytes": total_changed_bytes,
                    "optional_tools": {k: (v or "not installed") for k, v in optional_tools.items()},
                    "results": results,
                },
                indent=2,
            )
        )
    if not args.keep:
        shutil.rmtree(work_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
