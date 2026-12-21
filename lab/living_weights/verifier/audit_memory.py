"""Independent macOS unified-memory, hidden-copy, mmap, and Level-A/B/C auditor."""

from __future__ import annotations

import argparse
import json
import mmap
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SMOLLM_PATH = REPO_ROOT / "target/holdout-v3-data/hf_smollm2_135m.safetensors"
OUT_DIR = Path(__file__).resolve().parent

_SIZE_MULT = {"B": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}
_PEAK_RE = re.compile(r"Physical footprint \(peak\):\s*([0-9.]+)([BKMGT])")
_VMSTAT_KEYS = {
    "Pages free": "pages_free",
    "Pages wired down": "pages_wired",
    "Pages stored in compressor": "pages_stored_compressor",
    "Pages occupied by compressor": "pages_occupied_compressor",
    "Pageins": "pageins",
    "Pageouts": "pageouts",
    "Swapins": "swapins",
    "Swapouts": "swapouts",
}


def _parse_vmmap_size(num: str, unit: str) -> int:
    return int(round(float(num) * _SIZE_MULT[unit]))


def read_vm_stat() -> dict[str, int]:
    raw = subprocess.run(["vm_stat"], check=True, capture_output=True, text=True).stdout
    page_size = 16384
    m_ps = re.search(r"page size of (\d+) bytes", raw)
    if m_ps:
        page_size = int(m_ps.group(1))
    stats = {"page_size": page_size}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        if key in _VMSTAT_KEYS:
            stats[_VMSTAT_KEYS[key]] = int(val.strip().rstrip("."))
    return stats


def read_swap_used_bytes() -> int:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], check=True, capture_output=True, text=True).stdout
    m = re.search(r"used\s*=\s*([0-9.]+)([BKMG])", out)
    if not m:
        return 0
    return _parse_vmmap_size(m.group(1), m.group(2))


def sample_process_footprint(pid: int) -> dict:
    """Capture exact macOS footprint -j byte breakdown for a PID (never double-counts MLX)."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        json_path = Path(tf.name)
    try:
        subprocess.run(["footprint", "-p", str(pid), "-j", str(json_path)], check=True, capture_output=True, text=True)
        payload = json.loads(json_path.read_text())
    finally:
        json_path.unlink(missing_ok=True)
    proc = payload["processes"][0]
    cats = proc.get("categories", {})
    dirty_by_cat = {k: int(v.get("dirty", 0)) for k, v in cats.items() if v.get("dirty", 0) > 0}
    malloc_dirty = sum(v for k, v in dirty_by_cat.items() if k.startswith("Malloc"))
    ioaccel_dirty = sum(v for k, v in dirty_by_cat.items() if "IOAccelerator" in k or "(graphics)" in k)
    mapped_clean = sum(int(v.get("clean", 0)) for k, v in cats.items() if k == "mapped file")
    return {
        "phys_footprint_bytes": int(proc.get("footprint", 0)),
        "malloc_dirty_bytes": malloc_dirty,
        "graphics_dirty_bytes": ioaccel_dirty,
        "mapped_file_clean_bytes": mapped_clean,
        "top_dirty_categories": dict(sorted(dirty_by_cat.items(), key=lambda kv: kv[1], reverse=True)[:10]),
    }


def scan_vmmap(pid: int, watch_suffixes: tuple[str, ...] = (".safetensors", ".ptn", ".plw")) -> dict:
    """Read peak physical footprint and detect mapped weight files via vmmap."""
    summary = subprocess.run(["vmmap", "-summary", str(pid)], check=True, capture_output=True, text=True).stdout
    m_peak = _PEAK_RE.search(summary)
    peak_footprint = _parse_vmmap_size(m_peak.group(1), m_peak.group(2)) if m_peak else None

    full = subprocess.run(["vmmap", str(pid)], check=True, capture_output=True, text=True).stdout
    mapped_watch: list[dict] = []
    for line in full.splitlines():
        if line.startswith("mapped file") and any(s in line for s in watch_suffixes):
            m_sz = re.search(r"\[\s*([0-9.]+)([BKMGT])\s+([0-9.]+)([BKMGT])\s+([0-9.]+)([BKMGT])\s+([0-9.]+)([BKMGT])\]", line)
            path_part = line.split("SM=", 1)[-1].split(None, 1)[-1].strip() if "SM=" in line else line.strip()
            mapped_watch.append({
                "path": path_part,
                "virtual_bytes": _parse_vmmap_size(m_sz.group(1), m_sz.group(2)) if m_sz else None,
                "resident_bytes": _parse_vmmap_size(m_sz.group(3), m_sz.group(4)) if m_sz else None,
                "dirty_bytes": _parse_vmmap_size(m_sz.group(5), m_sz.group(6)) if m_sz else None,
            })
    return {
        "phys_footprint_peak_bytes": peak_footprint,
        "mapped_weight_files": mapped_watch,
    }


@dataclass(frozen=True)
class MemorySnapshot:
    label: str
    pid: int
    phys_footprint_bytes: int
    phys_footprint_peak_bytes: int | None
    malloc_dirty_bytes: int
    graphics_dirty_bytes: int
    mapped_file_clean_bytes: int
    mapped_weight_files: list[dict]
    ru_maxrss_bytes: int
    ru_inblock: int
    mx_active_bytes: int
    mx_peak_bytes: int
    mx_cache_bytes: int
    vm_stat: dict[str, int]
    swap_used_bytes: int


def take_snapshot(label: str, *, include_mlx: bool = True, pid: int | None = None) -> MemorySnapshot:
    target_pid = os.getpid() if pid is None else pid
    fp = sample_process_footprint(target_pid)
    vm = scan_vmmap(target_pid)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return MemorySnapshot(
        label=label,
        pid=target_pid,
        phys_footprint_bytes=fp["phys_footprint_bytes"],
        phys_footprint_peak_bytes=vm["phys_footprint_peak_bytes"],
        malloc_dirty_bytes=fp["malloc_dirty_bytes"],
        graphics_dirty_bytes=fp["graphics_dirty_bytes"],
        mapped_file_clean_bytes=fp["mapped_file_clean_bytes"],
        mapped_weight_files=vm["mapped_weight_files"],
        ru_maxrss_bytes=int(ru.ru_maxrss),
        ru_inblock=int(ru.ru_inblock),
        mx_active_bytes=int(mx.get_active_memory()) if include_mlx else 0,
        mx_peak_bytes=int(mx.get_peak_memory()) if include_mlx else 0,
        mx_cache_bytes=int(mx.get_cache_memory()) if include_mlx else 0,
        vm_stat=read_vm_stat(),
        swap_used_bytes=read_swap_used_bytes(),
    )


def evaluate_memory_audit(
    before: MemorySnapshot,
    after: MemorySnapshot,
    *,
    claim_level: str,
    compressed_weight_bytes: int,
    max_layer_bf16_bytes: int,
    model_bf16_bytes: int,
    bounded_tile_budget_bytes: int = 8 * 1024 * 1024,
    activation_budget_bytes: int = 64 * 1024 * 1024,
) -> dict:
    """Issue PASS/VETO for Level A / B / C memory claims using non-double-counted OS + MLX planes."""
    if claim_level not in ("A", "B", "C"):
        raise ValueError(f"claim_level must be A, B, or C; got {claim_level!r}")

    fp_delta = after.phys_footprint_bytes - before.phys_footprint_bytes
    fp_peak_delta = (
        (after.phys_footprint_peak_bytes or after.phys_footprint_bytes) - before.phys_footprint_bytes
    )
    malloc_delta = after.malloc_dirty_bytes - before.malloc_dirty_bytes
    mx_active_delta = after.mx_active_bytes - before.mx_active_bytes
    mx_peak_delta = after.mx_peak_bytes - before.mx_active_bytes
    rss_peak_delta = after.ru_maxrss_bytes - before.ru_maxrss_bytes
    swap_delta = after.swap_used_bytes - before.swap_used_bytes
    ps = after.vm_stat["page_size"]
    compressor_delta = (
        after.vm_stat["pages_occupied_compressor"] - before.vm_stat["pages_occupied_compressor"]
    ) * ps

    # Unexpected extra bytes beyond compressed payload on both MLX and OS planes.
    # NOTE: Never sum fp_peak_delta + mx_peak_delta; on Apple Silicon IOAccelerator overlaps both.
    peak_extra_mx = mx_peak_delta - compressed_weight_bytes
    peak_extra_os = fp_peak_delta - compressed_weight_bytes
    effective_peak_extra = max(peak_extra_mx, peak_extra_os, rss_peak_delta - compressed_weight_bytes)

    before_mapped_paths = {m["path"] for m in before.mapped_weight_files}
    new_raw_mmaps = [
        m for m in after.mapped_weight_files
        if m["path"] not in before_mapped_paths and m["path"].endswith(".safetensors")
    ]

    violations: list[str] = []
    if new_raw_mmaps:
        violations.append(f"hidden mmap of raw safetensors: {[m['path'] for m in new_raw_mmaps]}")

    host_copy_bytes = max(malloc_delta, rss_peak_delta - max(0, mx_peak_delta))
    if host_copy_bytes > max(bounded_tile_budget_bytes, max_layer_bf16_bytes // 2):
        violations.append(f"hidden host copy detected: malloc_delta={malloc_delta}B, host_excess={host_copy_bytes}B")

    if claim_level == "A":
        limit = int(1.25 * max_layer_bf16_bytes) + activation_budget_bytes
        if effective_peak_extra > limit:
            violations.append(
                f"Level A violated: peak_extra={effective_peak_extra}B > 1.25*layer+act={limit}B"
            )
    elif claim_level == "B":
        limit = bounded_tile_budget_bytes + activation_budget_bytes
        if effective_peak_extra > limit:
            violations.append(
                f"Level B violated: peak_extra={effective_peak_extra}B > tile_buf+act={limit}B "
                f"(max_layer={max_layer_bf16_bytes}B)"
            )
    elif claim_level == "C":
        limit = activation_budget_bytes
        if effective_peak_extra > limit:
            violations.append(
                f"Level C violated: peak_extra={effective_peak_extra}B > act_only={limit}B"
            )

    if effective_peak_extra >= int(0.8 * model_bf16_bytes):
        violations.append(f"transient full-model allocation suspected: peak_extra={effective_peak_extra}B")

    warnings: list[str] = []
    if swap_delta > 0:
        warnings.append(f"system swap used grew by {swap_delta}B during run")
    if compressor_delta > 16 * 1024 * 1024:
        warnings.append(f"system compressor grew by {compressor_delta}B during run (may reflect external processes)")
    if after.mx_cache_bytes > bounded_tile_budget_bytes + activation_budget_bytes:
        warnings.append(f"MLX allocator cache retains {after.mx_cache_bytes}B")

    return {
        "verdict": "PASS" if not violations else "VETO",
        "claim_level": claim_level,
        "violations": violations,
        "warnings": warnings,
        "metrics": {
            "compressed_weight_bytes": compressed_weight_bytes,
            "max_layer_bf16_bytes": max_layer_bf16_bytes,
            "model_bf16_bytes": model_bf16_bytes,
            "phys_footprint_delta_bytes": fp_delta,
            "phys_footprint_peak_delta_bytes": fp_peak_delta,
            "malloc_dirty_delta_bytes": malloc_delta,
            "ru_maxrss_peak_delta_bytes": rss_peak_delta,
            "mx_active_delta_bytes": mx_active_delta,
            "mx_peak_delta_bytes": mx_peak_delta,
            "mx_cache_end_bytes": after.mx_cache_bytes,
            "effective_peak_extra_bytes": effective_peak_extra,
            "new_raw_safetensors_mmaps": new_raw_mmaps,
            "pageins_delta": after.vm_stat["pageins"] - before.vm_stat["pageins"],
            "swap_used_delta_bytes": swap_delta,
            "compressor_delta_bytes": compressor_delta,
            "ru_inblock_delta": after.ru_inblock - before.ru_inblock,
        },
        "note": "Never sum phys_footprint and mx_peak; unified-memory IOAccelerator allocations appear in both.",
    }


def _audit_child_case(case: str) -> dict:
    """Run each self-test scenario in a clean subprocess so peak counters stay isolated."""
    mx.reset_peak_memory()
    mx.clear_cache()
    # Trigger Metal initialization before taking baseline snapshot.
    warm = mx.zeros((16,), dtype=mx.float32)
    mx.eval(warm)
    del warm
    mx.clear_cache()
    mx.reset_peak_memory()

    layer_bytes = 24 * 1024 * 1024
    model_bytes = 269 * 1024 * 1024
    before = take_snapshot("before")

    holder = None
    if case == "clean_level_b":
        tile = mx.zeros((1024 * 1024,), dtype=mx.uint8)
        mx.eval(tile)
        mx.synchronize()
        after = take_snapshot("after")
        return evaluate_memory_audit(
            before, after, claim_level="B",
            compressed_weight_bytes=0, max_layer_bf16_bytes=layer_bytes, model_bf16_bytes=model_bytes,
            bounded_tile_budget_bytes=4 * 1024 * 1024, activation_budget_bytes=16 * 1024 * 1024,
        )

    if case == "hidden_host_copy":
        # Invisible to mx.get_active_memory() and mx.get_peak_memory().
        holder = np.ones((40 * 1024 * 1024,), dtype=np.uint8)
        _ = int(holder[0]) + int(holder[-1])
        after = take_snapshot("after")
        return evaluate_memory_audit(
            before, after, claim_level="B",
            compressed_weight_bytes=0, max_layer_bf16_bytes=layer_bytes, model_bf16_bytes=model_bytes,
            bounded_tile_budget_bytes=4 * 1024 * 1024, activation_budget_bytes=16 * 1024 * 1024,
        )

    if case == "hidden_mmap":
        with SMOLLM_PATH.open("rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            _ = mm[0] + mm[mm.size() // 2]
            after = take_snapshot("after")
            mm.close()
        return evaluate_memory_audit(
            before, after, claim_level="B",
            compressed_weight_bytes=0, max_layer_bf16_bytes=layer_bytes, model_bf16_bytes=model_bytes,
            bounded_tile_budget_bytes=4 * 1024 * 1024, activation_budget_bytes=16 * 1024 * 1024,
        )

    if case == "transient_layer_spike":
        # Allocated and immediately deleted before `after` snapshot; caught by peak!
        tmp = mx.zeros((layer_bytes // 2,), dtype=mx.bfloat16)
        mx.eval(tmp)
        mx.synchronize()
        del tmp
        mx.clear_cache()
        after = take_snapshot("after")
        return evaluate_memory_audit(
            before, after, claim_level="B",
            compressed_weight_bytes=0, max_layer_bf16_bytes=layer_bytes, model_bf16_bytes=model_bytes,
            bounded_tile_budget_bytes=4 * 1024 * 1024, activation_budget_bytes=16 * 1024 * 1024,
        )

    raise ValueError(f"Unknown self-test case: {case}")


def run_self_test() -> dict:
    cases = ["clean_level_b", "hidden_host_copy", "hidden_mmap", "transient_layer_spike"]
    expected = {
        "clean_level_b": "PASS",
        "hidden_host_copy": "VETO",
        "hidden_mmap": "VETO",
        "transient_layer_spike": "VETO",
    }
    results: dict[str, dict] = {}
    all_ok = True
    for case in cases:
        proc = subprocess.run(
            [sys.executable, __file__, "--child-case", case],
            check=True, capture_output=True, text=True,
        )
        audit = json.loads(proc.stdout)
        matched = audit["verdict"] == expected[case]
        all_ok = all_ok and matched
        results[case] = {"expected": expected[case], "got": audit["verdict"], "matched": matched, "audit": audit}
    return {"passed": all_ok, "cases": results}


def audit_external_command(cmd: list[str]) -> dict:
    """Spawn cmd and capture OS footprint/vmmap peak plus exact wait4 child ru_maxrss."""
    vm_before = read_vm_stat()
    swap_before = read_swap_used_bytes()
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd)
    peak_fp = 0
    peak_vmmap = 0
    mapped_seen: dict[str, dict] = {}
    samples = 0
    rc: int | None = None
    child_ru_maxrss: int | None = None
    child_ru_inblock: int | None = None
    while True:
        pid_done, status, ru_child = os.wait4(proc.pid, os.WNOHANG)
        if pid_done == proc.pid:
            rc = os.waitstatus_to_exitcode(status)
            child_ru_maxrss = int(ru_child.ru_maxrss)
            child_ru_inblock = int(ru_child.ru_inblock)
            proc.returncode = rc
            break
        try:
            fp = sample_process_footprint(proc.pid)
            vm = scan_vmmap(proc.pid)
            peak_fp = max(peak_fp, fp["phys_footprint_bytes"])
            peak_vmmap = max(peak_vmmap, vm["phys_footprint_peak_bytes"] or 0)
            for item in vm["mapped_weight_files"]:
                mapped_seen[item["path"]] = item
            samples += 1
        except subprocess.CalledProcessError:
            pass
        time.sleep(0.05)
    elapsed_s = time.perf_counter() - t0
    vm_after = read_vm_stat()
    swap_after = read_swap_used_bytes()
    ps = vm_after["page_size"]
    return {
        "command": cmd,
        "returncode": rc,
        "elapsed_s": elapsed_s,
        "poll_samples": samples,
        "child_ru_maxrss_bytes": child_ru_maxrss,
        "child_ru_inblock": child_ru_inblock,
        "sampled_peak_phys_footprint_bytes": peak_fp if samples else None,
        "vmmap_peak_phys_footprint_bytes": peak_vmmap if peak_vmmap else None,
        "mapped_weight_files_seen": list(mapped_seen.values()),
        "swap_used_delta_bytes": swap_after - swap_before,
        "compressor_delta_bytes": (
            vm_after["pages_occupied_compressor"] - vm_before["pages_occupied_compressor"]
        ) * ps,
        "pageins_delta": vm_after["pageins"] - vm_before["pageins"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Honest macOS unified-memory & hidden-copy auditor")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--child-case", help=argparse.SUPPRESS)
    parser.add_argument("--exec", dest="exec_cmd", nargs=argparse.REMAINDER, help="Audit an external command")
    args = parser.parse_args()

    if args.child_case:
        print(json.dumps(_audit_child_case(args.child_case)))
        return 0

    if args.self_test:
        res = run_self_test()
        out_path = OUT_DIR / "memory_audit_self_test.json"
        out_path.write_text(json.dumps(res, indent=2) + "\n")
        print(f"memory-auditor self-test passed={res['passed']} -> {out_path}")
        for name, item in res["cases"].items():
            print(f"  [{'PASS' if item['matched'] else 'FAIL'}] {name}: expected={item['expected']} got={item['got']}")
        return 0 if res["passed"] else 1

    if args.exec_cmd:
        res = audit_external_command(args.exec_cmd)
        print(json.dumps(res, indent=2))
        return res["returncode"]

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
