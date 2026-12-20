#!/usr/bin/env python3
"""Reproducible 15-commit working-directory vault benchmark (stdlib-only).

Compares:
  1. prism vault (legacy PZM, --no-stat-cache)
  2. prism vault --v7 (PZS v7 auto L3 + stat-cache incremental)
  3. prism vault --ultra (PZS v7 ultra L9 + stat-cache incremental)
  4. separate tar + zstd -3 (15 revision archives)
  5. separate tar + zstd -19 (15 revision archives)
  6. git gc packfile reference (fresh repo containing only the 15 commits)

All work runs inside --work-dir (default: <repo>/target/w-vault/bench) and never
mutates the active repository checkout. Verifies 15/15 byte-exact SHA-256 tree
digests for every method.
"""

from __future__ import annotations

import argparse
import hashlib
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
    stdout_path: Optional[Path] = None,
    stdin_pipe: Optional[bytes] = None,
) -> Tuple[float, int, str]:
    """Run cmd and return (elapsed_ms, peak_rss_bytes, stdout_text)."""
    is_macos = sys.platform == "darwin"
    time_bin = "/usr/bin/time" if os.path.exists("/usr/bin/time") else None
    wrapped = cmd
    if time_bin:
        wrapped = [time_bin, "-l"] + cmd if is_macos else [time_bin, "-v"] + cmd

    t0 = time.perf_counter()
    if stdout_path is not None:
        with open(stdout_path, "wb") as fout:
            res = subprocess.run(
                wrapped,
                cwd=cwd,
                env=env,
                input=stdin_pipe,
                stdout=fout,
                stderr=subprocess.PIPE,
            )
        out_text = ""
        err_text = res.stderr.decode("utf-8", errors="replace")
    else:
        res = subprocess.run(
            wrapped,
            cwd=cwd,
            env=env,
            input=stdin_pipe,
            capture_output=True,
        )
        out_text = res.stdout.decode("utf-8", errors="replace")
        err_text = res.stderr.decode("utf-8", errors="replace")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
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
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            fp = os.path.join(root, name)
            if not os.path.islink(fp):
                total += os.path.getsize(fp)
    return total


def tree_digest(root: Path, ignore_git: bool = False) -> Tuple[str, int, int]:
    """Compute canonical (sha256_hex, file_count, total_bytes) of directory tree."""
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


def write_git_blob(repo: Path, sha: str, rel_path: str, mode_str: str, dest_root: Path) -> None:
    dest = dest_root / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    blob = subprocess.run(
        ["git", "-C", str(repo), "show", f"{sha}:{rel_path}"],
        capture_output=True,
        check=True,
    ).stdout
    with open(dest, "wb") as f:
        f.write(blob)
    mode = 0o755 if mode_str == "100755" else 0o644
    os.chmod(dest, mode)


def extract_initial_commit(repo: Path, sha: str, dest_root: Path) -> None:
    if dest_root.exists():
        shutil.rmtree(dest_root)
    dest_root.mkdir(parents=True, exist_ok=True)
    raw_tar = subprocess.run(
        ["git", "-C", str(repo), "archive", "--format=tar", sha],
        capture_output=True,
        check=True,
    ).stdout
    with tarfile.open(fileobj=__import__("io").BytesIO(raw_tar), mode="r:") as tf:
        tf.extractall(dest_root)


def apply_commit_diff(repo: Path, prev_sha: str, sha: str, dest_root: Path) -> int:
    """Update dest_root in-place from prev_sha to sha, touching only changed files."""
    raw = subprocess.run(
        ["git", "-C", str(repo), "diff", "--raw", "--no-renames", "-z", prev_sha, sha],
        capture_output=True,
        check=True,
    ).stdout
    parts = raw.split(b"\0")
    i = 0
    changed = 0
    while i < len(parts):
        hdr = parts[i]
        if not hdr:
            break
        hdr_s = hdr.decode("utf-8")
        # Format: ":old_mode new_mode old_oid new_oid status"
        fields = hdr_s.lstrip(":").split()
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
            write_git_blob(repo, sha, rel_path, new_mode, dest_root)
            changed += 1
        else:
            raise RuntimeError(f"unexpected git diff status {status} for {rel_path}")
    return changed


def bench_prism_vault(
    slug: str,
    name: str,
    prism_bin: Path,
    repo: Path,
    commits: List[str],
    expected: List[Tuple[str, int, int]],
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

    # Verify HEAD explicitly via CLI (full decompress + SHA-256).
    run_checked([str(prism_bin), "vault", "verify", str(vault_dir), "HEAD"])

    # Restore and verify all 15 revisions byte-exact against expected SHA-256.
    verified = 0
    latest_restore_ms = 0.0
    for idx, sid in enumerate(snap_ids):
        if restore_dir.exists():
            shutil.rmtree(restore_dir)
        ms, rss, _ = run_timed_rss(
            [str(prism_bin), "vault", "restore", str(vault_dir), sid, str(restore_dir)]
        )
        peak_rss = max(peak_rss, rss)
        if idx == len(snap_ids) - 1:
            latest_restore_ms = ms
        got_digest, got_files, got_bytes = tree_digest(restore_dir)
        if (got_digest, got_files, got_bytes) != expected[idx]:
            raise RuntimeError(
                f"{name}: revision {idx} ({commits[idx][:7]}) digest mismatch: "
                f"got {(got_digest[:12], got_files, got_bytes)} vs "
                f"expected {(expected[idx][0][:12], expected[idx][1], expected[idx][2])}"
            )
        verified += 1

    physical_bytes = dir_size_bytes(vault_dir)
    packs_bytes = dir_size_bytes(vault_dir / "packs")
    manifests_bytes = dir_size_bytes(vault_dir / "manifests")
    index_bytes = dir_size_bytes(vault_dir / "index")
    total_logical = sum(e[2] for e in expected)
    shutil.rmtree(work_dir)
    shutil.rmtree(restore_dir)
    return {
        "mode": name,
        "physical_bytes": physical_bytes,
        "packs_bytes": packs_bytes,
        "manifests_bytes": manifests_bytes,
        "index_dir_bytes": index_bytes,
        "total_logical_bytes": total_logical,
        "dedup_ratio": total_logical / physical_bytes if physical_bytes else 0.0,
        "init_ms": snap_ms[0],
        "median_inc_ms": statistics.median(snap_ms[1:]),
        "total_snap_ms": sum(snap_ms),
        "latest_restore_ms": latest_restore_ms,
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

    for idx, sha in enumerate(commits):
        if idx == 0:
            extract_initial_commit(repo, sha, work_dir)
        else:
            apply_commit_diff(repo, commits[idx - 1], sha, work_dir)
        tar_path = base_dir / f"tz{level}_tmp.tar"
        zst_path = out_dir / f"rev_{idx:02d}.tar.zst"
        t0 = time.perf_counter()
        # Deterministic tar creation via Python tarfile? Use system tar for speed.
        run_checked(["tar", "-cf", str(tar_path), "-C", str(work_dir), "."])
        _, rss, _ = run_timed_rss([zstd_bin, f"-{level}", "-q", "-f", str(tar_path), "-o", str(zst_path)])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tar_path.unlink()
        snap_ms.append(elapsed_ms)
        peak_rss = max(peak_rss, rss)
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
        got = tree_digest(restore_dir)
        if got != expected[idx]:
            raise RuntimeError(f"{name}: revision {idx} digest mismatch")
        verified += 1

    physical_bytes = dir_size_bytes(out_dir)
    total_logical = sum(e[2] for e in expected)
    shutil.rmtree(work_dir)
    shutil.rmtree(restore_dir)
    return {
        "mode": name,
        "physical_bytes": physical_bytes,
        "packs_bytes": physical_bytes,
        "manifests_bytes": 0,
        "index_dir_bytes": 0,
        "total_logical_bytes": total_logical,
        "dedup_ratio": total_logical / physical_bytes if physical_bytes else 0.0,
        "init_ms": snap_ms[0],
        "median_inc_ms": statistics.median(snap_ms[1:]),
        "total_snap_ms": sum(snap_ms),
        "latest_restore_ms": latest_restore_ms,
        "peak_rss_bytes": peak_rss,
        "verified": f"{verified}/{len(commits)}",
        "median_inc_cache_hits": 0,
        "median_inc_files_hashed": 0,
    }


def bench_git_gc(
    repo: Path,
    commits: List[str],
    expected: List[Tuple[str, int, int]],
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
        with tarfile.open(fileobj=__import__("io").BytesIO(raw_tar), mode="r:") as tf:
            tf.extractall(restore_dir)
        if idx == len(ref_shas) - 1:
            latest_restore_ms = (time.perf_counter() - t0) * 1000.0
        if tree_digest(restore_dir) != expected[idx]:
            raise RuntimeError(f"git gc: revision {idx} digest mismatch")
        verified += 1

    total_logical = sum(e[2] for e in expected)
    shutil.rmtree(restore_dir)
    return {
        "mode": "git gc (pack)",
        "physical_bytes": pack_bytes,
        "git_total_bytes": total_git_bytes,
        "packs_bytes": pack_bytes,
        "manifests_bytes": 0,
        "index_dir_bytes": 0,
        "total_logical_bytes": total_logical,
        "dedup_ratio": total_logical / pack_bytes if pack_bytes else 0.0,
        "init_ms": snap_ms[0],
        "median_inc_ms": statistics.median(snap_ms[1:]),
        "total_snap_ms": sum(snap_ms),
        "latest_restore_ms": latest_restore_ms,
        "peak_rss_bytes": peak_rss,
        "verified": f"{verified}/{len(commits)}",
        "median_inc_cache_hits": 0,
        "median_inc_files_hashed": 0,
    }


def fmt_mb(n: int) -> str:
    return f"{n / (1024 * 1024):.2f} MiB"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument("--prism-bin", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=None)
    ap.add_argument("--commits", type=int, default=15)
    ap.add_argument("--keep", action="store_true", help="keep temp benchmark directory")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    repo = args.repo.resolve()
    prism_bin = (args.prism_bin or (repo / "target" / "w-vault" / "release" / "prism")).resolve()
    if not prism_bin.is_file():
        raise SystemExit(f"prism binary not found: {prism_bin}")
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise SystemExit("zstd binary not found on PATH")
    work_dir = (args.work_dir or (repo / "target" / "w-vault" / "bench")).resolve()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    commits = select_commits(repo, args.commits)
    print(f"Benchmarking {len(commits)} commits: {commits[0][:7]} .. {commits[-1][:7]}")
    print(f"Platform: {platform.platform()} / {platform.machine()} | prism: {prism_bin}")

    # Compute ground-truth tree digests once.
    gt_dir = work_dir / "ground_truth"
    expected: List[Tuple[str, int, int]] = []
    for idx, sha in enumerate(commits):
        if idx == 0:
            extract_initial_commit(repo, sha, gt_dir)
        else:
            apply_commit_diff(repo, commits[idx - 1], sha, gt_dir)
        d = tree_digest(gt_dir)
        expected.append(d)
    shutil.rmtree(gt_dir)
    total_logical = sum(e[2] for e in expected)
    print(
        f"Total logical across {len(commits)} revisions: {total_logical:,} B ({fmt_mb(total_logical)})"
    )
    print(
        f"Rev 0 files={expected[0][1]} ({fmt_mb(expected[0][2])}) -> "
        f"Rev {len(commits)-1} files={expected[-1][1]} ({fmt_mb(expected[-1][2])})"
    )

    results = []
    results.append(
        bench_prism_vault(
            "legacy",
            "prism vault (legacy PZM, no-cache)",
            prism_bin,
            repo,
            commits,
            expected,
            work_dir,
            ["--no-stat-cache"],
        )
    )
    results.append(
        bench_prism_vault(
            "v7",
            "prism vault --v7 (stat-cache)",
            prism_bin,
            repo,
            commits,
            expected,
            work_dir,
            ["--v7"],
        )
    )
    results.append(
        bench_prism_vault(
            "ultra",
            "prism vault --ultra (stat-cache)",
            prism_bin,
            repo,
            commits,
            expected,
            work_dir,
            ["--ultra"],
        )
    )
    results.append(bench_tar_zstd(zstd_bin, 3, repo, commits, expected, work_dir))
    results.append(bench_tar_zstd(zstd_bin, 19, repo, commits, expected, work_dir))
    results.append(bench_git_gc(repo, commits, expected, work_dir))

    print()
    header = (
        f"{'Mode':<35} {'Storage':>12} {'Dedup':>7} {'Init ms':>9} "
        f"{'Med Inc ms':>11} {'Restore ms':>11} {'Peak RSS':>10} {'Verified':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['mode']:<35} {r['physical_bytes']:>10,} B {r['dedup_ratio']:>6.2f}x "
            f"{r['init_ms']:>9.1f} {r['median_inc_ms']:>11.1f} "
            f"{r['latest_restore_ms']:>11.1f} {r['peak_rss_bytes']/(1024*1024):>8.1f} MB "
            f"{r['verified']:>8}"
        )
    print()
    for r in results:
        if r["mode"].startswith("prism vault"):
            print(
                f"  {r['mode']}: packs={r['packs_bytes']:,} B, manifests={r['manifests_bytes']:,} B, "
                f"index_dir={r['index_dir_bytes']:,} B, med_inc_cache_hits={r['median_inc_cache_hits']}, "
                f"med_inc_hashed={r['median_inc_files_hashed']}"
            )
        elif r["mode"] == "git gc (pack)":
            print(f"  git gc total .git/={r['git_total_bytes']:,} B (packfile={r['physical_bytes']:,} B)")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "commits": commits,
                    "platform": platform.platform(),
                    "machine": platform.machine(),
                    "total_logical_bytes": total_logical,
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
