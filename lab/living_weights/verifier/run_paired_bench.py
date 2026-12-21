"""Canonical paired fresh-process benchmark harness with contamination guard and bootstrap CIs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[3]
COMPETING_PROCS = (
    "cargo", "rustc", "clang", "clang++", "ld", "lld", "dsymutil", "metal",
    "metallib", "python", "python3", "Python", "pytest", "ninja", "make", "cmake",
)


def read_loadavg() -> tuple[float, float, float]:
    return os.getloadavg()


def detect_competing_processes(cpu_threshold_pct: float = 25.0) -> list[dict]:
    """Flag active build/GPU/Python/VM processes competing for CPU, memory bandwidth, or Metal."""
    out = subprocess.run(
        ["ps", "-axo", "pid=,pcpu=,rss=,args="],
        check=True, capture_output=True, text=True,
    ).stdout
    my_pid = os.getpid()
    offenders: list[dict] = []
    for line in out.splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) < 4:
            continue
        pid = int(parts[0])
        if pid == my_pid:
            continue
        pcpu = float(parts[1])
        rss_bytes = int(parts[2]) * 1024
        args = parts[3]
        comm = Path(args.split()[0]).name
        is_watched = any(name in comm for name in COMPETING_PROCS) or "VirtualMachine" in args or "ParavirtualizedGraphics" in args
        if pcpu >= cpu_threshold_pct and (is_watched or pcpu >= 50.0):
            offenders.append({"pid": pid, "pcpu": pcpu, "rss_bytes": rss_bytes, "comm": comm, "args": args[:140]})
    return offenders


def check_environment_clean(max_load1: float = 4.0, cpu_threshold_pct: float = 25.0) -> dict:
    load1, load5, load15 = read_loadavg()
    offenders = detect_competing_processes(cpu_threshold_pct)
    is_clean = load1 <= max_load1 and not offenders
    return {
        "clean": is_clean,
        "loadavg": [load1, load5, load15],
        "max_load1": max_load1,
        "offenders": offenders,
    }


def _git_metadata() -> dict:
    head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
    status = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], capture_output=True, text=True)
    return {
        "head": head.stdout.strip() if head.returncode == 0 else "unknown",
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def _summary_stats(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "median": float(med),
        "iqr": float(q3 - q1),
        "q1": float(q1),
        "q3": float(q3),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


def bootstrap_paired_ratio_ci(
    a_vals: list[float],
    b_vals: list[float],
    *,
    n_resamples: int = 10000,
    seed: int = 20261221,
) -> dict:
    """Bootstrap 95% CI over geometric mean of paired B/A ratios."""
    if len(a_vals) != len(b_vals) or len(a_vals) < 2:
        raise ValueError("Paired bootstrap requires equal-length sequences with >= 2 pairs")
    ratios = np.asarray([b / a for a, b in zip(a_vals, b_vals)], dtype=np.float64)
    if np.any(ratios <= 0):
        raise ValueError("Paired ratios must be strictly positive")
    log_r = np.log(ratios)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(log_r), size=(n_resamples, len(log_r)))
    boot_geomeans = np.exp(np.mean(log_r[idx], axis=1))
    lo, hi = np.percentile(boot_geomeans, [2.5, 97.5])
    return {
        "per_pair_ratios_b_over_a": [float(v) for v in ratios],
        "median_ratio": float(np.median(ratios)),
        "geomean_ratio": float(math.exp(float(np.mean(log_r)))),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_resamples": n_resamples,
        "seed": seed,
    }


def _run_child_workload(cmd_template: list[str], result_json_path: Path) -> dict:
    """Execute one fresh-process workload; child writes its metrics JSON to result_json_path."""
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["PRISM_BENCH_OUT"] = str(result_json_path)
    load_before = list(read_loadavg())
    t0 = time.perf_counter()
    proc = subprocess.run(cmd_template, env=env, capture_output=True, text=True)
    wall_s = time.perf_counter() - t0
    load_after = list(read_loadavg())
    if proc.returncode != 0:
        raise RuntimeError(f"Benchmark child failed (rc={proc.returncode}): {proc.stderr[-500:]}")
    if result_json_path.exists():
        data = json.loads(result_json_path.read_text())
    else:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    data["subprocess_wall_s"] = wall_s
    data["loadavg_before"] = load_before
    data["loadavg_after"] = load_after
    return data


def run_paired_benchmark(
    name: str,
    cmd_a: list[str],
    cmd_b: list[str],
    *,
    label_a: str = "A",
    label_b: str = "B",
    pairs: int = 5,
    seed: int = 20261221,
    allow_contaminated: bool = False,
    smoke: bool = False,
    max_load1: float = 4.0,
    out_prefix: Path | None = None,
) -> dict:
    if pairs < 5 and not smoke:
        raise ValueError(f"Headline paired benchmark requires pairs >= 5 (got {pairs}); pass --smoke only for testing")

    env_pre = check_environment_clean(max_load1=max_load1)
    if not env_pre["clean"] and not allow_contaminated:
        raise RuntimeError(
            f"Refusing contaminated benchmark run: loadavg={env_pre['loadavg']}, "
            f"offenders={env_pre['offenders']}. Wait for quiet machine or pass --allow-contaminated "
            "(results will be flagged contaminated=true)."
        )

    rng = random.Random(seed)
    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        for pair_idx in range(pairs):
            order = [("A", label_a, cmd_a), ("B", label_b, cmd_b)]
            if rng.random() < 0.5:
                order.reverse()
            for slot_idx, (side, label, cmd) in enumerate(order):
                out_file = Path(tmp) / f"p{pair_idx}_{side}.json"
                sample = _run_child_workload(cmd, out_file)
                row = {
                    "pair_idx": pair_idx,
                    "slot_idx": slot_idx,
                    "side": side,
                    "label": label,
                    "cold_ms": float(sample["cold_ms"]),
                    "warm_median_ms": float(sample["warm_median_ms"]),
                    "warm_iters_ms": sample.get("warm_iters_ms", []),
                    "peak_phys_footprint_bytes": sample.get("peak_phys_footprint_bytes"),
                    "steady_phys_footprint_bytes": sample.get("steady_phys_footprint_bytes"),
                    "mx_active_bytes": sample.get("mx_active_bytes"),
                    "mx_peak_bytes": sample.get("mx_peak_bytes"),
                    "disk_read_bytes": sample.get("disk_read_bytes"),
                    "swap_delta_bytes": sample.get("swap_delta_bytes"),
                    "compressor_delta_bytes": sample.get("compressor_delta_bytes"),
                    "subprocess_wall_s": sample["subprocess_wall_s"],
                    "loadavg_before": sample["loadavg_before"],
                    "loadavg_after": sample["loadavg_after"],
                }
                rows.append(row)

    env_post = check_environment_clean(max_load1=max_load1)
    by_pair_a = sorted((r for r in rows if r["side"] == "A"), key=lambda r: r["pair_idx"])
    by_pair_b = sorted((r for r in rows if r["side"] == "B"), key=lambda r: r["pair_idx"])

    warm_a = [r["warm_median_ms"] for r in by_pair_a]
    warm_b = [r["warm_median_ms"] for r in by_pair_b]
    cold_a = [r["cold_ms"] for r in by_pair_a]
    cold_b = [r["cold_ms"] for r in by_pair_b]

    report = {
        "benchmark": name,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git": _git_metadata(),
        "platform": {"macos": platform.mac_ver()[0], "python": platform.python_version(), "machine": platform.machine()},
        "pairs": pairs,
        "smoke": smoke,
        "seed": seed,
        "contaminated": not (env_pre["clean"] and env_post["clean"]),
        "env_pre": env_pre,
        "env_post": env_post,
        "label_a": label_a,
        "label_b": label_b,
        "warm_summary": {
            "A": _summary_stats(warm_a),
            "B": _summary_stats(warm_b),
            "paired_ratio_b_over_a": bootstrap_paired_ratio_ci(warm_a, warm_b, seed=seed),
        },
        "cold_summary": {
            "A": _summary_stats(cold_a),
            "B": _summary_stats(cold_b),
            "paired_ratio_b_over_a": bootstrap_paired_ratio_ci(cold_a, cold_b, seed=seed),
        },
        "raw_samples": rows,
    }

    if out_prefix is not None:
        json_out = out_prefix.with_suffix(".json")
        csv_out = out_prefix.with_suffix(".csv")
        json_out.write_text(json.dumps(report, indent=2) + "\n")
        fieldnames = [
            "pair_idx", "slot_idx", "side", "label", "cold_ms", "warm_median_ms",
            "peak_phys_footprint_bytes", "steady_phys_footprint_bytes", "mx_active_bytes",
            "mx_peak_bytes", "disk_read_bytes", "swap_delta_bytes", "compressor_delta_bytes",
            "subprocess_wall_s", "loadavg_before", "loadavg_after",
        ]
        with csv_out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r[k] for k in fieldnames})
    return report


def _run_self_test() -> dict:
    # 1. Verify contamination guard refuses when given impossible max_load1 threshold.
    refused = False
    try:
        run_paired_benchmark(
            "guard_test",
            [sys.executable, "-c", "print('{}')"],
            [sys.executable, "-c", "print('{}')"],
            pairs=5,
            max_load1=0.0001,
            allow_contaminated=False,
        )
    except RuntimeError:
        refused = True

    # 2. Verify paired randomized fresh-process run + JSON/CSV persistence + bootstrap CI.
    toy = (
        "import json, os, time, numpy as np\n"
        "t0 = time.perf_counter()\n"
        "a = np.ones((2000, 2000), dtype=np.float32)\n"
        "_ = float(a.sum())\n"
        "cold = (time.perf_counter() - t0) * 1e3\n"
        "iters = []\n"
        "for _ in range(3):\n"
        "    s = time.perf_counter()\n"
        "    _ = float(a.sum())\n"
        "    iters.append((time.perf_counter() - s) * 1e3)\n"
        "out = {'cold_ms': cold, 'warm_median_ms': float(np.median(iters)), 'warm_iters_ms': iters}\n"
        "open(os.environ['PRISM_BENCH_OUT'], 'w').write(json.dumps(out))\n"
    )
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "smoke"
        rep = run_paired_benchmark(
            "self_test_smoke",
            [sys.executable, "-c", toy],
            [sys.executable, "-c", toy],
            label_a="toy_a",
            label_b="toy_b",
            pairs=5,
            allow_contaminated=True,
            out_prefix=prefix,
        )
        json_exists = prefix.with_suffix(".json").exists()
        csv_exists = prefix.with_suffix(".csv").exists()
        n_rows = len(rep["raw_samples"])
        orders = {
            tuple(r["side"] for r in sorted((x for x in rep["raw_samples"] if x["pair_idx"] == p), key=lambda x: x["slot_idx"]))
            for p in range(5)
        }
        ci = rep["warm_summary"]["paired_ratio_b_over_a"]
        ci_valid = ci["ci95_low"] <= ci["geomean_ratio"] <= ci["ci95_high"]

    passed = refused and json_exists and csv_exists and n_rows == 10 and ci_valid and len(orders) == 2
    return {
        "passed": passed,
        "contamination_guard_refused": refused,
        "json_exists": json_exists,
        "csv_exists": csv_exists,
        "n_rows": n_rows,
        "both_orders_observed": len(orders) == 2,
        "ci_brackets_geomean": ci_valid,
        "ci_sample": ci,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired fresh-process benchmark harness")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--check-env", action="store_true")
    parser.add_argument("--name", default="paired_bench")
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    parser.add_argument("--cmd-a", nargs="+", help="Command for A (use --cmd-a ... --cmd-b ...)")
    parser.add_argument("--cmd-b", nargs="+", help="Command for B")
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--max-load1", type=float, default=4.0)
    parser.add_argument("--allow-contaminated", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", help="Output path prefix (writes .json and .csv)")
    args = parser.parse_args()

    if args.check_env:
        env = check_environment_clean(max_load1=args.max_load1)
        print(json.dumps(env, indent=2))
        return 0 if env["clean"] else 1

    if args.self_test:
        res = _run_self_test()
        out_path = OUT_DIR / "paired_bench_self_test.json"
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        print(f"paired-bench self-test passed={res['passed']} -> {out_path}")
        return 0 if res["passed"] else 1

    if not args.cmd_a or not args.cmd_b:
        parser.error("--cmd-a and --cmd-b are required unless --self-test or --check-env")

    out_prefix = Path(args.out) if args.out else OUT_DIR / args.name
    rep = run_paired_benchmark(
        args.name,
        args.cmd_a,
        args.cmd_b,
        label_a=args.label_a,
        label_b=args.label_b,
        pairs=args.pairs,
        seed=args.seed,
        allow_contaminated=args.allow_contaminated,
        smoke=args.smoke,
        max_load1=args.max_load1,
        out_prefix=out_prefix,
    )
    print(json.dumps({
        "benchmark": rep["benchmark"],
        "contaminated": rep["contaminated"],
        "warm_ratio": rep["warm_summary"]["paired_ratio_b_over_a"],
        "cold_ratio": rep["cold_summary"]["paired_ratio_b_over_a"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
