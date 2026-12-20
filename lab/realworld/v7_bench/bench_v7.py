#!/usr/bin/env python3
"""Multi-competitor Prism v7 benchmark harness (Python 3 stdlib only).

Measures CLI codecs (and an optional in-memory codec driver) on identical
inputs, thread counts, and SHA-256-verified fresh-process round trips.
Missing tools are reported explicitly as unavailable and never extrapolated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
BOOTSTRAP_RESAMPLES = 1000
INCOMPRESSIBLE_REL_CAP = 0.001
INCOMPRESSIBLE_ABS_CAP = 64
SMALL_FILE_BYTES = 65536


@dataclass(frozen=True)
class InputItem:
    name: str
    path: Path
    category: str
    size_bytes: int
    sha256: str
    source_group: str = "adhoc"
    license_name: str = "local"
    split: str = "dev"


@dataclass(frozen=True)
class CodecSpec:
    name: str
    family: str
    binary: str
    enc_args: tuple[str, ...]
    dec_args: tuple[str, ...]
    window_log: str
    threads: int
    is_prism: bool
    stdin_enc_args: tuple[str, ...] | None = None
    stdin_dec_args: tuple[str, ...] | None = None
    note: str = ""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_text(cmd: list[str], timeout: float = 5.0) -> str | None:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (proc.stdout or proc.stderr or "").strip()
    return text or None


def first_line(cmd: list[str], match: str | None = None) -> str | None:
    text = run_text(cmd)
    if not text:
        return None
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if match:
        low = match.lower()
        for line in lines:
            if low in line.lower():
                return line
    return lines[0] if lines else None


def detect_cpu_and_ram() -> tuple[str, int | None]:
    if platform.system() == "Darwin":
        cpu = run_text(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor() or "unknown"
        ram_txt = run_text(["sysctl", "-n", "hw.memsize"])
        return cpu.strip(), int(ram_txt) if ram_txt and ram_txt.isdigit() else None
    cpu = platform.processor() or "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                cpu = line.partition(":")[2].strip() or cpu
                break
    ram_bytes: int | None = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    ram_bytes = int(parts[1]) * 1024
                break
    return cpu, ram_bytes


def detect_rustc_version() -> str:
    if rustc_env := os.environ.get("RUSTC"):
        if ver := first_line([rustc_env, "-Vv"]):
            return ver
    if found := shutil.which("rustc"):
        if ver := first_line([found, "-Vv"]):
            return ver
    rustup_dir = Path.home() / ".rustup" / "toolchains"
    pinned = rustup_dir / "1.100.0-aarch64-apple-darwin" / "bin" / "rustc"
    if pinned.is_file() and os.access(pinned, os.X_OK):
        if ver := first_line([str(pinned), "-Vv"]):
            return f"{ver} (rustup fallback; not in PATH)"
    if rustup_dir.is_dir():
        for tc in sorted(rustup_dir.iterdir()):
            cand = tc / "bin" / "rustc"
            if cand.is_file() and os.access(cand, os.X_OK):
                if ver := first_line([str(cand), "-Vv"]):
                    return f"{ver} (rustup fallback; not in PATH)"
    return "missing"


def collect_environment(threads: int, pin_cpu: int | None) -> dict:
    cpu, ram_bytes = detect_cpu_and_ram()
    git_sha = run_text(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]) or "unknown"
    dirty_out = run_text(["git", "-C", str(REPO_ROOT), "status", "--porcelain"])
    has_proc = Path("/proc/self/status").is_file()
    time_bin = "/usr/bin/time" if os.access("/usr/bin/time", os.X_OK) else None
    if has_proc:
        rss_backend = "proc_vmhwm"
    elif time_bin and platform.system() == "Darwin":
        rss_backend = "usr_bin_time_l"
    elif time_bin:
        rss_backend = "usr_bin_time_v"
    else:
        rss_backend = "unavailable"
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "os": platform.system(),
        "kernel": platform.release(),
        "platform": platform.platform(),
        "arch": platform.machine(),
        "cpu_model": cpu,
        "cpu_cores": os.cpu_count(),
        "ram_bytes": ram_bytes,
        "python_version": sys.version.split()[0],
        "rustc_version": detect_rustc_version(),
        "git_sha": git_sha,
        "git_dirty": bool(dirty_out),
        "threads": threads,
        "pin_cpu": pin_cpu,
        "rss_backend": rss_backend,
    }


def probe_prism_v7_flags(prism_bin: Path, flags: tuple[str, ...]) -> bool:
    proc = subprocess.run(
        [str(prism_bin), "compress", *flags, "-T", "1", "-c", "-"],
        input=b"x",
        capture_output=True,
    )
    return proc.returncode == 0 and proc.stdout.startswith(b"PZS\x07")


def resolve_prism_bin(explicit: str | None) -> Path | None:
    candidates = [explicit, os.environ.get("PRISM_BIN"), str(REPO_ROOT / "target/release/prism")]
    for raw in candidates:
        if not raw:
            continue
        path = Path(raw)
        if path.is_file() and os.access(path, os.X_OK):
            return path.resolve()
    return None


def build_codecs(
    prism_bin: Path | None,
    threads: int,
    requested: set[str] | None,
    include_xz: bool,
    v7_flag: str,
    v7_ultra_flag: str,
) -> tuple[list[CodecSpec], dict[str, dict]]:
    availability: dict[str, dict] = {}
    specs: list[CodecSpec] = []

    def want(name: str) -> bool:
        return requested is None or name in requested

    def register(spec: CodecSpec, version: str | None) -> None:
        if not want(spec.name):
            return
        if spec.threads != threads and spec.is_prism and threads > 1:
            availability[spec.name] = {
                "status": "skipped_single_thread_only",
                "binary": spec.binary,
                "version": version,
                "window_log": spec.window_log,
            }
            return
        availability[spec.name] = {
            "status": "available",
            "binary": spec.binary,
            "version": version,
            "window_log": spec.window_log,
            "note": spec.note,
        }
        specs.append(spec)

    if prism_bin is not None:
        pver = first_line([str(prism_bin), "--version"]) or "unknown"
        p = str(prism_bin)
        t_str = str(threads)
        register(CodecSpec("prism-v1-6", "prism", p, ("compress", "-6", "-T", t_str, "-c"), ("decompress", "-c"), "block_log<=26", threads, True, ("compress", "-6", "-T", t_str, "-", "-"), ("decompress", "-", "-"), "default PZS v1 CRC32"), pver)
        register(CodecSpec("prism-lzx-6", "prism", p, ("compress", "--lzx", "-6", "-T", t_str, "-c"), ("decompress", "-c"), "level_default", threads, True, ("compress", "--lzx", "-6", "-T", t_str, "-", "-"), ("decompress", "-", "-"), "PZS v3 opt-in"), pver)
        register(CodecSpec("prism-lzx-22", "prism", p, ("compress", "--lzx", "-22", "-T", t_str, "-c"), ("decompress", "-c"), "level_default<=30", threads, True, ("compress", "--lzx", "-22", "-T", t_str, "-", "-"), ("decompress", "-", "-"), "PZS v3 opt-in"), pver)
        for name, flag, note in (
            ("prism-table", "--table", "PZS v5 single-thread"),
            ("prism-text", "--text", "PZS v4 single-thread"),
            ("prism-raster", "--raster", "PZS v6 single-thread"),
        ):
            register(CodecSpec(name, "prism", p, ("compress", flag, "-c"), ("decompress", "-c"), "preset", 1, True, ("compress", flag, "-", "-"), ("decompress", "-", "-"), note), pver)

        # Probe actual CLI behavior instead of --help text (usage strings may lag new flags).
        if probe_prism_v7_flags(prism_bin, (v7_flag,)):
            register(CodecSpec("prism-v7", "prism", p, ("compress", v7_flag, "-T", t_str, "-c"), ("decompress", "-c"), "v7_auto", threads, True, ("compress", v7_flag, "-T", t_str, "-", "-"), ("decompress", "-", "-"), "PZS v7 auto"), pver)
        elif want("prism-v7"):
            availability["prism-v7"] = {"status": "unavailable_flag_not_in_cli", "binary": p, "version": pver, "window_log": None}

        extra = tuple(v7_ultra_flag.split())
        ultra_flags = extra if (extra and extra[0].startswith("--")) else (v7_flag, *extra)
        if probe_prism_v7_flags(prism_bin, ultra_flags):
            register(CodecSpec("prism-v7-ultra", "prism", p, ("compress", *ultra_flags, "-T", t_str, "-c"), ("decompress", "-c"), "v7_ultra", threads, True, ("compress", *ultra_flags, "-T", t_str, "-", "-"), ("decompress", "-", "-"), "PZS v7 ultra"), pver)
        elif want("prism-v7-ultra"):
            availability["prism-v7-ultra"] = {"status": "unavailable_flag_not_in_cli", "binary": p, "version": pver, "window_log": None}
    else:
        for name in ("prism-v1-6", "prism-lzx-6", "prism-lzx-22", "prism-table", "prism-text", "prism-raster", "prism-v7", "prism-v7-ultra"):
            if want(name):
                availability[name] = {"status": "missing", "binary": None, "version": None, "window_log": None}

    def probe_cli(
        name: str,
        family: str,
        exe: str,
        ver_args: list[str],
        enc_args: tuple[str, ...],
        dec_args: tuple[str, ...],
        window_log: str,
        note: str = "",
    ) -> None:
        if not want(name):
            return
        found = shutil.which(exe)
        if not found:
            availability[name] = {"status": "missing", "binary": None, "version": None, "window_log": window_log}
            return
        ver = first_line([found, *ver_args])
        register(CodecSpec(name, family, found, enc_args, dec_args, window_log, threads, False, enc_args, dec_args, note), ver)

    t_str = str(threads)
    probe_cli("zstd-3", "zstd", "zstd", ["--version"], ("-3", f"-T{t_str}", "-q", "-c"), ("-dq", "-c"), "21 (2 MiB)")
    probe_cli("zstd-19", "zstd", "zstd", ["--version"], ("-19", f"-T{t_str}", "-q", "-c"), ("-dq", "-c"), "23 (8 MiB)")
    probe_cli("zstd-22", "zstd", "zstd", ["--version"], ("-22", "--ultra", f"-T{t_str}", "-q", "-c"), ("-dq", "-c"), "27 (128 MiB)")
    probe_cli("brotli-5", "brotli", "brotli", ["--version"], ("-q", "5", "-w", "24", "-c"), ("-dc",), "24 (16 MiB)", "single-thread CLI")
    probe_cli("brotli-11", "brotli", "brotli", ["--version"], ("-q", "11", "-w", "24", "-c"), ("-dc",), "24 (16 MiB)", "single-thread CLI")
    probe_cli("gzip-6", "gzip", "gzip", ["--version"], ("-6", "-c"), ("-dc",), "15 (32 KiB)", "single-thread CLI")
    probe_cli("lz4-1", "lz4", "lz4", ["--version"], ("-1", "-q", "-c"), ("-dq", "-c"), "16 (64 KiB)", "CLI default thread mode")
    if include_xz:
        probe_cli("xz-6", "xz", "xz", ["--version"], ("-6", f"-T{t_str}", "-c"), ("-dc",), "23 (8 MiB)")

    return specs, availability


def load_inputs(manifest_path: Path | None, data_dir: Path | None, adhoc_paths: list[str], default_category: str) -> list[InputItem]:
    items: list[InputItem] = []
    if manifest_path is not None:
        if data_dir is None:
            raise SystemExit("--data-dir is required with --manifest")
        with manifest_path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                rel = row["file"]
                path = (data_dir / rel).resolve()
                if not path.is_file():
                    raise SystemExit(f"missing manifest input: {path}")
                actual_sha = sha256_file(path)
                expected_sha = row["sha256"].strip().lower()
                if actual_sha != expected_sha:
                    raise SystemExit(f"SHA-256 mismatch for {rel}: expected {expected_sha}, got {actual_sha}")
                size = path.stat().st_size
                if "bytes" in row and row["bytes"].strip() and int(row["bytes"]) != size:
                    raise SystemExit(f"byte count mismatch for {rel}: expected {row['bytes']}, got {size}")
                items.append(InputItem(
                    name=rel,
                    path=path,
                    category=row.get("category", "").strip() or default_category,
                    size_bytes=size,
                    sha256=actual_sha,
                    source_group=row.get("source_group", "").strip() or "manifest",
                    license_name=row.get("license", "").strip() or "unspecified",
                    split=row.get("split", "").strip() or "dev",
                ))
    for raw in adhoc_paths:
        target = Path(raw).resolve()
        paths = sorted(p for p in target.rglob("*") if p.is_file()) if target.is_dir() else [target]
        if not paths:
            raise SystemExit(f"no files found under {target}")
        for path in paths:
            label = path.relative_to(target).as_posix() if target.is_dir() else path.name
            items.append(InputItem(
                name=label,
                path=path,
                category=default_category,
                size_bytes=path.stat().st_size,
                sha256=sha256_file(path),
            ))
    if not items:
        raise SystemExit("provide --manifest + --data-dir and/or --inputs")
    return items


def with_pin(cmd: list[str], pin_cpu: int | None) -> list[str]:
    if pin_cpu is not None and shutil.which("taskset"):
        return ["taskset", "-c", str(pin_cpu), *cmd]
    return cmd


def _read_vmhwm_kb(pid: int) -> int | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1])
    except OSError:
        return None
    return None


def run_timed(cmd: list[str], stdin_path: Path, stdout_path: Path, pin_cpu: int | None) -> tuple[int, int, str]:
    full = with_pin(cmd, pin_cpu)
    with stdin_path.open("rb") as fin, stdout_path.open("wb") as fout:
        t0 = time.perf_counter_ns()
        proc = subprocess.run(full, stdin=fin, stdout=fout, stderr=subprocess.PIPE)
        elapsed_ns = time.perf_counter_ns() - t0
    return proc.returncode, elapsed_ns, proc.stderr.decode("utf-8", errors="replace")


def probe_peak_rss_kb(cmd: list[str], stdin_path: Path, stdout_path: Path, rss_backend: str, pin_cpu: int | None) -> tuple[int | None, str]:
    full = with_pin(cmd, pin_cpu)
    if rss_backend == "proc_vmhwm":
        peak = 0
        with stdin_path.open("rb") as fin, stdout_path.open("wb") as fout:
            proc = subprocess.Popen(full, stdin=fin, stdout=fout, stderr=subprocess.DEVNULL)
            while proc.poll() is None:
                val = _read_vmhwm_kb(proc.pid)
                if val is not None and val > peak:
                    peak = val
                time.sleep(0.00025)
            rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"RSS probe failed ({rc}): {full}")
        return (peak, "proc_vmhwm") if peak > 512 else (None, "proc_vmhwm_subms")
    if rss_backend == "usr_bin_time_l":
        with stdin_path.open("rb") as fin, stdout_path.open("wb") as fout:
            proc = subprocess.run(["/usr/bin/time", "-l", *full], stdin=fin, stdout=fout, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            raise RuntimeError(f"RSS probe failed ({proc.returncode}): {full}")
        err = proc.stderr.decode("utf-8", errors="replace")
        match = re.search(r"^\s*(\d+)\s+maximum resident set size\b", err, re.MULTILINE)
        return (int(match.group(1)) // 1024, "usr_bin_time_l") if match else (None, "unavailable")
    if rss_backend == "usr_bin_time_v":
        with stdin_path.open("rb") as fin, stdout_path.open("wb") as fout:
            proc = subprocess.run(["/usr/bin/time", "-v", *full], stdin=fin, stdout=fout, stderr=subprocess.PIPE)
        if proc.returncode != 0:
            raise RuntimeError(f"RSS probe failed ({proc.returncode}): {full}")
        err = proc.stderr.decode("utf-8", errors="replace")
        match = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", err)
        return (int(match.group(1)), "usr_bin_time_v") if match else (None, "unavailable")
    return None, "unavailable"


def probe_streaming_ttfb(spec: CodecSpec, compressed_path: Path, expected_sha: str, pin_cpu: int | None) -> tuple[bool, int | None]:
    """Pipe compressed bytes over stdin->stdout so the decoder has no input size hint."""
    if spec.stdin_dec_args is None:
        return False, None
    cmd = with_pin([spec.binary, *spec.stdin_dec_args], pin_cpu)
    data = compressed_path.read_bytes()
    t0 = time.perf_counter_ns()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    def feed() -> None:
        try:
            proc.stdin.write(data)
            proc.stdin.close()
        except BrokenPipeError:
            pass

    writer = threading.Thread(target=feed, daemon=True)
    writer.start()
    digest = hashlib.sha256()
    ttfb_ns: int | None = None
    first = proc.stdout.read(1)
    if first:
        ttfb_ns = time.perf_counter_ns() - t0
        digest.update(first)
    elif expected_sha == hashlib.sha256(b"").hexdigest():
        ttfb_ns = time.perf_counter_ns() - t0
    for chunk in iter(lambda: proc.stdout.read(1 << 16), b""):
        digest.update(chunk)
    stderr = proc.stderr.read().decode("utf-8", errors="replace")
    rc = proc.wait()
    writer.join(timeout=5.0)
    if rc != 0:
        raise RuntimeError(f"streaming decode failed for {spec.name} ({rc}): {stderr}")
    ok = digest.hexdigest() == expected_sha
    if not ok:
        raise RuntimeError(f"streaming decode SHA-256 mismatch for {spec.name}")
    return True, ttfb_ns


def frame_magic_note(spec: CodecSpec, compressed_path: Path) -> str:
    if not spec.is_prism:
        return ""
    head = compressed_path.read_bytes()[:4]
    if len(head) == 4 and head[:3] == b"PZS":
        return f"PZS-v{head[3]}"
    return head.hex()


def percentile(sorted_vals: list[float], pct: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def summarize_ns(samples: list[int]) -> dict[str, float]:
    s = sorted(float(x) for x in samples)
    q1 = percentile(s, 25.0)
    q3 = percentile(s, 75.0)
    return {
        "median_ns": statistics.median(s),
        "iqr_ns": q3 - q1,
        "min_ns": s[0],
        "max_ns": s[-1],
    }


def bootstrap_ratio_ci(num_samples: list[int], den_samples: list[int], seed: int) -> tuple[float, float]:
    """95% bootstrap CI for median(num) / median(den)."""
    rng = random.Random(seed)
    n, d = len(num_samples), len(den_samples)
    ratios: list[float] = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        nm = statistics.median(num_samples[rng.randrange(n)] for _ in range(n))
        dm = statistics.median(den_samples[rng.randrange(d)] for _ in range(d))
        if dm > 0:
            ratios.append(nm / dm)
    ratios.sort()
    return percentile(ratios, 2.5), percentile(ratios, 97.5)


def mb_per_sec(raw_bytes: int, ns: float) -> float:
    return round(raw_bytes * 1000.0 / ns, 2) if ns > 0 else 0.0


def run_cli_benchmark(
    items: list[InputItem],
    specs: list[CodecSpec],
    warmup: int,
    rounds: int,
    small_rounds: int,
    seed: int,
    rss_backend: str,
    pin_cpu: int | None,
    raw_csv_path: Path,
) -> dict[str, dict]:
    order_rng = random.Random(seed)
    results: dict[str, dict] = {}
    raw_rows: list[list] = []

    with tempfile.TemporaryDirectory(prefix="prism-v7-bench-") as td:
        work = Path(td)
        for item in items:
            item_rounds = small_rounds if item.size_bytes < SMALL_FILE_BYTES else rounds
            per_codec: dict[str, dict] = {}
            samples: dict[str, dict[str, list[int]]] = {
                s.name: {"enc": [], "dec": [], "sizes": [], "frame_shas": [], "magic": []}
                for s in specs
            }
            comp_paths = {s.name: work / f"{s.name}.comp" for s in specs}
            dec_path = work / "decoded.bin"

            for r in range(-warmup, item_rounds):
                round_order = list(specs)
                order_rng.shuffle(round_order)
                for spec in round_order:
                    comp_path = comp_paths[spec.name]
                    rc, enc_ns, err = run_timed([spec.binary, *spec.enc_args], item.path, comp_path, pin_cpu)
                    if rc != 0:
                        raise RuntimeError(f"{spec.name} encode failed on {item.name} ({rc}): {err}")
                    rc2, dec_ns, err2 = run_timed([spec.binary, *spec.dec_args], comp_path, dec_path, pin_cpu)
                    if rc2 != 0:
                        raise RuntimeError(f"{spec.name} decode failed on {item.name} ({rc2}): {err2}")
                    got_sha = sha256_file(dec_path)
                    if got_sha != item.sha256:
                        raise RuntimeError(f"CORRUPTION: {spec.name} SHA-256 mismatch on {item.name}")
                    if r < 0:
                        continue
                    packed = comp_path.stat().st_size
                    frame_sha = sha256_file(comp_path)
                    magic = frame_magic_note(spec, comp_path)
                    samples[spec.name]["enc"].append(enc_ns)
                    samples[spec.name]["dec"].append(dec_ns)
                    samples[spec.name]["sizes"].append(packed)
                    samples[spec.name]["frame_shas"].append(frame_sha)
                    samples[spec.name]["magic"].append(magic)
                    raw_rows.append([
                        "cli", r, item.name, item.category, spec.name, spec.threads, spec.window_log,
                        item.size_bytes, packed, enc_ns, dec_ns, "", frame_sha, "true", magic,
                    ])

            for spec in specs:
                comp_path = comp_paths[spec.name]
                enc_rss, rss_meth = probe_peak_rss_kb([spec.binary, *spec.enc_args], item.path, comp_path, rss_backend, pin_cpu)
                dec_rss, _ = probe_peak_rss_kb([spec.binary, *spec.dec_args], comp_path, dec_path, rss_backend, pin_cpu)
                stream_ok, ttfb_ns = probe_streaming_ttfb(spec, comp_path, item.sha256, pin_cpu)
                b = samples[spec.name]
                unique_sizes = sorted(set(b["sizes"]))
                enc_st = summarize_ns(b["enc"])
                dec_st = summarize_ns(b["dec"])
                unique_magics = sorted(set(m for m in b["magic"] if m))
                per_codec[spec.name] = {
                    "is_prism": spec.is_prism,
                    "threads": spec.threads,
                    "window_log": spec.window_log,
                    "packed_bytes": unique_sizes[0],
                    "size_spread_bytes": unique_sizes[-1] - unique_sizes[0],
                    "frame_sha256": b["frame_shas"][0],
                    "ratio_raw_over_packed": round(item.size_bytes / max(unique_sizes[0], 1), 4),
                    "enc_samples_ns": b["enc"],
                    "dec_samples_ns": b["dec"],
                    "enc_median_ns": enc_st["median_ns"],
                    "enc_iqr_ns": enc_st["iqr_ns"],
                    "enc_min_ns": enc_st["min_ns"],
                    "enc_max_ns": enc_st["max_ns"],
                    "enc_mb_s": mb_per_sec(item.size_bytes, enc_st["median_ns"]),
                    "dec_median_ns": dec_st["median_ns"],
                    "dec_iqr_ns": dec_st["iqr_ns"],
                    "dec_min_ns": dec_st["min_ns"],
                    "dec_max_ns": dec_st["max_ns"],
                    "dec_mb_s": mb_per_sec(item.size_bytes, dec_st["median_ns"]),
                    "enc_rss_kb": enc_rss,
                    "dec_rss_kb": dec_rss,
                    "rss_method": rss_meth,
                    "streaming_decode_ok": stream_ok,
                    "ttfb_ms": round(ttfb_ns / 1e6, 3) if ttfb_ns is not None else None,
                    "verified_sha256": True,
                    "frame_magic": ",".join(unique_magics),
                    "rounds": item_rounds,
                }

            z3 = per_codec.get("zstd-3")
            for cname, rec in per_codec.items():
                if z3 is None or cname == "zstd-3":
                    continue
                rec["delta_pct_vs_zstd3"] = round((rec["packed_bytes"] - z3["packed_bytes"]) * 100.0 / max(z3["packed_bytes"], 1), 2)
                ci_seed = seed ^ int.from_bytes(hashlib.blake2b(f"{item.name}:{cname}".encode("utf-8"), digest_size=4).digest(), "little")
                e_lo, e_hi = bootstrap_ratio_ci(rec["enc_samples_ns"], z3["enc_samples_ns"], ci_seed)
                d_lo, d_hi = bootstrap_ratio_ci(rec["dec_samples_ns"], z3["dec_samples_ns"], ci_seed ^ 0xA5A5A5A5)
                rec["enc_ratio_ci95_vs_zstd3"] = [round(e_lo, 4), round(e_hi, 4)]
                rec["dec_ratio_ci95_vs_zstd3"] = [round(d_lo, 4), round(d_hi, 4)]
                rec["strict_joint_win_zstd3"] = (
                    rec["packed_bytes"] < z3["packed_bytes"]
                    and rec["enc_median_ns"] < z3["enc_median_ns"]
                    and rec["dec_median_ns"] < z3["dec_median_ns"]
                )
                rec["robust_joint_win_zstd3"] = (
                    rec["packed_bytes"] < z3["packed_bytes"] and e_hi < 1.0 and d_hi < 1.0
                )
                rec["ten_x_size_and_enc_zstd3"] = (
                    10 * rec["packed_bytes"] <= z3["packed_bytes"]
                    and 10 * rec["enc_median_ns"] <= z3["enc_median_ns"]
                )
                rec["ten_x_dec_zstd3"] = 10 * rec["dec_median_ns"] <= z3["dec_median_ns"]

            results[item.name] = {
                "category": item.category,
                "raw_bytes": item.size_bytes,
                "sha256": item.sha256,
                "source_group": item.source_group,
                "license": item.license_name,
                "split": item.split,
                "codecs": per_codec,
            }

    with raw_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow([
            "mode", "round", "file", "category", "codec", "threads", "window_log",
            "raw_bytes", "packed_bytes", "enc_ns", "dec_ns", "ttfb_ns",
            "frame_sha256", "verified_sha256", "frame_magic",
        ])
        writer.writerows(raw_rows)
    return results


def run_codec_bin(codec_bin: Path, items: list[InputItem], spec_list: str, warmup: int, rounds: int, out_csv: Path) -> list[dict]:
    """Run an external in-memory benchmark binary emitting round CSV lines."""
    rows: list[dict] = []
    for item in items:
        proc = subprocess.run(
            [str(codec_bin), spec_list, str(rounds), str(warmup), str(item.path)],
            capture_output=True, text=True, check=True,
        )
        reader = csv.DictReader(proc.stdout.splitlines())
        for row in reader:
            if row.get("ok") not in ("1", "true", "True"):
                raise RuntimeError(f"codec-bin reported failed verification on {item.name}: {row}")
            if int(row["round"]) >= 0:
                row["file"] = item.name
                row["category"] = item.category
                rows.append(row)
    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return rows


def run_equal_transform_control(
    control_cmd: str,
    items: list[InputItem],
    specs: list[CodecSpec],
    out_csv: Path,
    pin_cpu: int | None,
) -> list[dict]:
    """Compress the transformed stream emitted by a diagnostic command with non-Prism baselines."""
    diag_specs = [s for s in specs if not s.is_prism]
    rows: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="prism-eq-ctrl-") as td:
        work = Path(td)
        for item in items:
            transformed = work / "transformed.bin"
            cmd = [*control_cmd.split(), str(item.path), str(transformed)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                rows.append({"file": item.name, "codec": "transform", "status": f"skipped:{proc.returncode}"})
                continue
            trans_bytes = transformed.stat().st_size
            trans_sha = sha256_file(transformed)
            dec_path = work / "dec.bin"
            for spec in diag_specs:
                comp_path = work / f"{spec.name}.comp"
                rc, _, err = run_timed([spec.binary, *spec.enc_args], transformed, comp_path, pin_cpu)
                if rc != 0:
                    raise RuntimeError(f"equal-transform {spec.name} encode failed on {item.name}: {err}")
                rc2, _, err2 = run_timed([spec.binary, *spec.dec_args], comp_path, dec_path, pin_cpu)
                if rc2 != 0 or sha256_file(dec_path) != trans_sha:
                    raise RuntimeError(f"equal-transform {spec.name} decode failed on {item.name}: {err2}")
                rows.append({
                    "file": item.name,
                    "category": item.category,
                    "raw_bytes": item.size_bytes,
                    "transformed_bytes": trans_bytes,
                    "codec": spec.name,
                    "packed_bytes": comp_path.stat().st_size,
                    "status": "ok",
                })
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        fields = ["file", "category", "raw_bytes", "transformed_bytes", "codec", "packed_bytes", "status"]
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def incompressible_ok(raw_bytes: int, packed_bytes: int) -> bool:
    cap = math.floor(raw_bytes * (1.0 + INCOMPRESSIBLE_REL_CAP)) + INCOMPRESSIBLE_ABS_CAP if raw_bytes >= SMALL_FILE_BYTES else raw_bytes + INCOMPRESSIBLE_ABS_CAP
    return packed_bytes <= cap


def build_summaries(file_results: dict[str, dict], specs: list[CodecSpec]) -> dict:
    prism_names = [s.name for s in specs if s.is_prism]
    categories: dict[str, list[str]] = {}
    for fname, rec in file_results.items():
        categories.setdefault(rec["category"], []).append(fname)

    cat_summary: dict[str, dict] = {}
    for cat, names in sorted(categories.items()):
        cat_summary[cat] = {}
        for pname in prism_names:
            entries = [file_results[n]["codecs"][pname] for n in names if pname in file_results[n]["codecs"]]
            compared = [e for e in entries if "strict_joint_win_zstd3" in e]
            cat_summary[cat][pname] = {
                "files": len(entries),
                "compared_vs_zstd3": len(compared),
                "strict_joint_wins": sum(e["strict_joint_win_zstd3"] for e in compared),
                "robust_joint_wins": sum(e["robust_joint_win_zstd3"] for e in compared),
                "size_wins": sum(
                    file_results[n]["codecs"][pname]["packed_bytes"] < file_results[n]["codecs"]["zstd-3"]["packed_bytes"]
                    for n in names
                    if "zstd-3" in file_results[n]["codecs"] and pname in file_results[n]["codecs"]
                ),
                "ten_x_size_and_enc": sum(e["ten_x_size_and_enc_zstd3"] for e in compared),
                "ten_x_dec": sum(e["ten_x_dec_zstd3"] for e in compared),
                "incomp_gate_pass": sum(incompressible_ok(file_results[n]["raw_bytes"], file_results[n]["codecs"][pname]["packed_bytes"]) for n in names) if cat == "incompressible" else None,
            }

    all_names = list(file_results)
    largest_name = max(all_names, key=lambda n: file_results[n]["raw_bytes"])
    subsets = {"with_largest": all_names}
    if len(all_names) > 1:
        subsets["without_largest"] = [n for n in all_names if n != largest_name]

    totals: dict[str, dict] = {}
    for label, names in subsets.items():
        raw_total = sum(file_results[n]["raw_bytes"] for n in names)
        codec_totals = {}
        for s in specs:
            packed = sum(file_results[n]["codecs"][s.name]["packed_bytes"] for n in names if s.name in file_results[n]["codecs"])
            codec_totals[s.name] = {"packed_bytes": packed, "ratio_raw_over_packed": round(raw_total / max(packed, 1), 4)}
        totals[label] = {"raw_bytes": raw_total, "excluded": largest_name if label == "without_largest" else None, "codecs": codec_totals}

    losses: list[dict] = []
    worst_size: dict | None = None
    worst_enc: dict | None = None
    worst_dec: dict | None = None
    for fname, rec in file_results.items():
        z3 = rec["codecs"].get("zstd-3")
        if z3 is None:
            continue
        for pname in prism_names:
            p = rec["codecs"].get(pname)
            if p is None:
                continue
            size_delta = p["delta_pct_vs_zstd3"]
            enc_slow = p["enc_median_ns"] / max(z3["enc_median_ns"], 1.0)
            dec_slow = p["dec_median_ns"] / max(z3["dec_median_ns"], 1.0)
            if size_delta > 0 or enc_slow > 1.0 or dec_slow > 1.0:
                losses.append({
                    "file": fname,
                    "category": rec["category"],
                    "codec": pname,
                    "size_delta_pct_vs_zstd3": size_delta,
                    "enc_slowdown_x_vs_zstd3": round(enc_slow, 3),
                    "dec_slowdown_x_vs_zstd3": round(dec_slow, 3),
                })
            if worst_size is None or size_delta > worst_size["size_delta_pct_vs_zstd3"]:
                worst_size = {"file": fname, "codec": pname, "size_delta_pct_vs_zstd3": size_delta}
            if worst_enc is None or enc_slow > worst_enc["enc_ratio_vs_zstd3"]:
                worst_enc = {"file": fname, "codec": pname, "enc_ratio_vs_zstd3": round(enc_slow, 3)}
            if worst_dec is None or dec_slow > worst_dec["dec_ratio_vs_zstd3"]:
                worst_dec = {"file": fname, "codec": pname, "dec_ratio_vs_zstd3": round(dec_slow, 3)}

    return {
        "by_category": cat_summary,
        "byte_weighted_totals": totals,
        "strongest_counterexample": {"worst_size": worst_size, "worst_encode": worst_enc, "worst_decode": worst_dec},
        "honest_losses": losses,
    }


def strip_samples(file_results: dict[str, dict]) -> dict[str, dict]:
    cleaned: dict[str, dict] = {}
    for fname, rec in file_results.items():
        cleaned[fname] = {
            **rec,
            "codecs": {
                cname: {k: v for k, v in crecord.items() if not k.endswith("_samples_ns")}
                for cname, crecord in rec["codecs"].items()
            },
        }
    return cleaned


def render_markdown(report: dict) -> str:
    env = report["environment"]
    lines = [
        "# Prism v7 Benchmark Scorecard (CLI End-to-End)",
        "",
        f"- **Timestamp (UTC):** `{env['timestamp_utc']}`",
        f"- **Git SHA / dirty:** `{env['git_sha']}` (`dirty={env['git_dirty']}`)",
        f"- **Host:** `{env['cpu_model']}` ({env['arch']}, {env['cpu_cores']} cores, RAM={env['ram_bytes']} B, `{env['platform']}`)",
        f"- **rustc:** `{env['rustc_version']}` | **Python:** `{env['python_version']}`",
        f"- **Threads:** `{env['threads']}` | **CPU pin:** `{env['pin_cpu']}` | **RSS backend:** `{env['rss_backend']}`",
        f"- **Seed / warmup / rounds / small-rounds:** `{report['seed']}` / `{report['warmup']}` / `{report['rounds']}` / `{report['small_rounds']}`",
        f"- **Reproduce:** `{report['reproduce_command']}`",
        "",
        "## Codec Availability & Disclosed Windows",
        "",
        "| Codec | Status | Version | Window Log | Notes |",
        "| --- | --- | --- | --- | --- |",
    ]
    for cname, info in report["availability"].items():
        lines.append(f"| `{cname}` | `{info['status']}` | {info.get('version') or '—'} | {info.get('window_log') or '—'} | {info.get('note', '')} |")

    lines += ["", "## Byte-Weighted Totals (With & Without Largest File)", ""]
    for label, tot in report["summaries"]["byte_weighted_totals"].items():
        excl = f" (excluded `{tot['excluded']}`)" if tot["excluded"] else ""
        lines += [f"### {label}{excl} — {tot['raw_bytes']:,} raw B", "", "| Codec | Packed B | Ratio (raw/packed) |", "| --- | ---: | ---: |"]
        for cname, ctot in tot["codecs"].items():
            lines.append(f"| `{cname}` | {ctot['packed_bytes']:,} | {ctot['ratio_raw_over_packed']:.4f} |")
        lines.append("")

    lines += ["## Category Win Counts vs `zstd-3`", "", "| Category | Prism Mode | Files | Strict Joint | Robust Joint (95% CI) | Size Wins | 10× Size+Enc | 10× Dec | Incomp Gate |", "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for cat, modes in report["summaries"]["by_category"].items():
        for pname, m in modes.items():
            gate = "—" if m["incomp_gate_pass"] is None else f"{m['incomp_gate_pass']}/{m['files']}"
            lines.append(
                f"| `{cat}` | `{pname}` | {m['files']} | {m['strict_joint_wins']}/{m['compared_vs_zstd3']} | "
                f"{m['robust_joint_wins']}/{m['compared_vs_zstd3']} | {m['size_wins']}/{m['compared_vs_zstd3']} | "
                f"{m['ten_x_size_and_enc']} | {m['ten_x_dec']} | {gate} |"
            )

    lines += [
        "",
        "## Per-File Results (Decimal MB/s, Fresh-Process SHA-256 Verified)",
        "",
        "| File | Category | Raw B | Codec | Magic | Packed B | Ratio | Δ% vs zstd-3 | Enc Med ms (IQR) | Enc MB/s | Dec Med ms (IQR) | Dec MB/s | Enc/Dec RSS KiB | TTFB ms | SHA-256 |",
        "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for fname, rec in report["files"].items():
        for cname, c in rec["codecs"].items():
            d_pct = f"{c['delta_pct_vs_zstd3']:+.2f}%" if "delta_pct_vs_zstd3" in c else "—"
            er = str(c["enc_rss_kb"]) if c["enc_rss_kb"] is not None else "—"
            dr = str(c["dec_rss_kb"]) if c["dec_rss_kb"] is not None else "—"
            ttfb = f"{c['ttfb_ms']:.2f}" if c["ttfb_ms"] is not None else "—"
            lines.append(
                f"| `{fname}` | `{rec['category']}` | {rec['raw_bytes']:,} | `{cname}` | `{c['frame_magic'] or '—'}` | "
                f"{c['packed_bytes']:,} | {c['ratio_raw_over_packed']:.3f} | {d_pct} | "
                f"{c['enc_median_ns']/1e6:.3f} ({c['enc_iqr_ns']/1e6:.3f}) | {c['enc_mb_s']:.1f} | "
                f"{c['dec_median_ns']/1e6:.3f} ({c['dec_iqr_ns']/1e6:.3f}) | {c['dec_mb_s']:.1f} | "
                f"{er}/{dr} | {ttfb} | PASS |"
            )

    ce = report["summaries"]["strongest_counterexample"]
    lines += [
        "",
        "## Strongest Counterexample & Honest Losses",
        "",
        f"- **Worst size vs `zstd-3`:** `{ce['worst_size']}`",
        f"- **Worst encode time ratio vs `zstd-3` (>1.0 = slower):** `{ce['worst_encode']}`",
        f"- **Worst decode time ratio vs `zstd-3` (>1.0 = slower):** `{ce['worst_decode']}`",
        f"- **Total (file, prism_mode) rows losing on ≥1 axis vs `zstd-3`:** `{len(report['summaries']['honest_losses'])}`",
        "",
        "## Caveats",
        "",
        "- CLI timings include process spawn, file I/O, detection, framing, and checksums equally across all codecs (no `--verify` asymmetry).",
        "- Peak RSS is collected in a separate untimed probe so polling does not perturb wall-clock timings.",
        "- Unknown-size streaming decode (`stdin -> stdout`) and TTFB are probed separately; whole-file codecs may buffer until EOF.",
        "- Use `--codec-bin` for in-memory library measurements and keep CLI vs library tables separate.",
    ]
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, help="TSV manifest with file, sha256, and optional category/bytes/license/source_group/split")
    ap.add_argument("--data-dir", type=Path, help="directory containing files listed in --manifest")
    ap.add_argument("--inputs", nargs="*", default=[], help="ad-hoc files or directories (e.g. samples/)")
    ap.add_argument("--category", default="adhoc", help="default category when not supplied by manifest")
    ap.add_argument("--prism", help="path to prism CLI binary (default: $PRISM_BIN or target/release/prism)")
    ap.add_argument("--prism-modes", help="comma-separated subset of codecs to run")
    ap.add_argument("--v7-flag", default="--v7", help="CLI flag for PZS v7 auto mode (default: --v7)")
    ap.add_argument("--v7-ultra-flag", default="--ultra", help="CLI flag(s) for PZS v7 ultra mode (standalone if starting with --, else appended to --v7-flag; default: --ultra)")
    ap.add_argument("--include-xz", action="store_true", help="include optional xz-6 baseline")
    ap.add_argument("--threads", type=int, default=1, help="thread count for multi-thread-capable codecs (default: 1)")
    ap.add_argument("--pin-cpu", type=int, default=None, help="Linux taskset CPU core pin")
    ap.add_argument("--warmup", type=int, default=1, help="discarded warmup rounds (default: 1)")
    ap.add_argument("--rounds", type=int, default=9, help="measured rounds for files >= 64 KiB (default: 9)")
    ap.add_argument("--small-rounds", type=int, default=15, help="measured rounds for files < 64 KiB (default: 15)")
    ap.add_argument("--seed", type=int, default=20261220, help="RNG seed for rotating order and bootstrap CIs")
    ap.add_argument("--codec-bin", type=Path, help="optional in-memory codec driver binary")
    ap.add_argument("--codec-bin-specs", default="v7:3,v7:9,zstd:3,zstd:19,zstd:22,br:5,br:11")
    ap.add_argument("--equal-transform-control", help="diagnostic command taking <in> <transformed_out>")
    ap.add_argument("--out-dir", type=Path, required=True, help="output directory for CSV, JSON, and Markdown scorecard")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.threads < 1 or args.rounds < 1 or args.small_rounds < 1 or args.warmup < 0:
        raise SystemExit("threads/rounds/small-rounds must be >= 1 and warmup >= 0")

    items = load_inputs(args.manifest, args.data_dir, args.inputs, args.category)
    prism_bin = resolve_prism_bin(args.prism)
    requested = {s.strip() for s in args.prism_modes.split(",") if s.strip()} if args.prism_modes else None
    specs, availability = build_codecs(prism_bin, args.threads, requested, args.include_xz, args.v7_flag, args.v7_ultra_flag)
    if not specs:
        raise SystemExit("no runnable codecs found")

    env = collect_environment(args.threads, args.pin_cpu)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = args.out_dir / "raw_samples.csv"

    file_results = run_cli_benchmark(
        items, specs, args.warmup, args.rounds, args.small_rounds,
        args.seed, env["rss_backend"], args.pin_cpu, raw_csv,
    )
    summaries = build_summaries(file_results, specs)

    report = {
        "schema_version": 1,
        "harness": "lab/realworld/v7_bench/bench_v7.py",
        "reproduce_command": " ".join(sys.argv),
        "seed": args.seed,
        "warmup": args.warmup,
        "rounds": args.rounds,
        "small_rounds": args.small_rounds,
        "environment": env,
        "availability": availability,
        "files": strip_samples(file_results),
        "summaries": summaries,
    }

    if args.codec_bin:
        inmem_csv = args.out_dir / "inmemory_samples.csv"
        rows = run_codec_bin(args.codec_bin.resolve(), items, args.codec_bin_specs, args.warmup, args.rounds, inmem_csv)
        report["inmemory_rows"] = len(rows)

    if args.equal_transform_control:
        eq_csv = args.out_dir / "equal_transform.csv"
        eq_rows = run_equal_transform_control(args.equal_transform_control, items, specs, eq_csv, args.pin_cpu)
        report["equal_transform_rows"] = len(eq_rows)

    (args.out_dir / "scorecard.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "scorecard.md").write_text(render_markdown(report), encoding="utf-8")
    print(f"wrote {args.out_dir / 'scorecard.md'} ({len(items)} files, {len(specs)} codecs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
